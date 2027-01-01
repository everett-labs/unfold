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

//! Spline fitting, pricing, and distribution regressions.

use std::array;

use approx::assert_abs_diff_eq;
use approx::assert_abs_diff_ne;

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
use crate::audit_surface;
use crate::calibrate::SplineConfig;
use crate::calibrate::basis::Basis;
use crate::calibrate::candidate::Candidate;
use crate::calibrate::probe::coupled_cut;
use crate::calibrate::qp::Qp;
use crate::calibrate::qp::Row;
use crate::calibrate::quotes::EuropeanCall;
use crate::calibrate::quotes::ExpiryObservations;
use crate::calibrate::quotes::GUARD;
use crate::calibrate::quotes::LocalWidth;
use crate::calibrate::quotes::PendingLoss;
use crate::calibrate::quotes::expand_outside;
use crate::calibrate::quotes::observations;
use crate::ir::contract::ResolvedQuoteSelection;
use crate::ir::prices::NormalizedCall;
use crate::ir::spline::ExpirySpline;
use crate::ir::spline::SplineSolution;
use crate::ir::surface::FittedSurface;
use crate::parity::ParitySolver;
use crate::pricing::american::TerminalPrices;
use crate::pricing::black::black_price;
use crate::pricing::black::normalized_call_from_w;
use crate::query::expiry::listed_expiries;
use crate::score_quotes;
use crate::support::testing::load_fixture;
use crate::unfold;
use crate::unfold_with;

#[test]
fn coupled_cut_retains_full_clearance_across_the_calendar_boundary() {
    // The gap rose from 0.99 to 1.01 times the limit. Reaching 0.25
    // requires moving 0.74 below the starting point in units of the limit.
    let tick = 0.25;
    let limit = 0.5 * tick;
    let cut = |row, trial| coupled_cut(row, &[trial], 1.01 * limit, limit, tick);
    let slope = Row::var(0) * limit;
    for base in [0., 1e16] {
        let excess = cut(Row::constant(base) + slope.clone(), 0.02).unwrap();
        assert_abs_diff_eq!(excess.eval(&[0.02]), 0.38, epsilon = 1e-12);
        assert_abs_diff_eq!(excess.eval(&[-0.74]), 0., epsilon = 1e-12);
    }
    // A repeat at zero projected movement still needs the full correction.
    let repeat = cut(slope.clone(), 0.).unwrap();
    assert_abs_diff_eq!(repeat.eval(&[0.]), 0.38, epsilon = 1e-12);
    assert!(cut(slope.clone() - slope.clone(), 0.02).is_none());
    assert!(cut(slope * f64::NAN, 0.02).is_none());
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
fn engine_matches_one_shot_fits() -> crate::Result<()> {
    let chain = load_fixture("ext_bimodal_event");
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
fn engine_anchors_only_the_requested_fit() -> crate::Result<()> {
    let mut chain = load_fixture("ext_bimodal_event");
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
    assert!(
        (adjusted - target).abs() < (fresh - target).abs(),
        "ATM normalized call, previous={target:.10}, plain={fresh:.10}, anchored={adjusted:.10}"
    );
    Ok(())
}

#[test]
fn quote_selection_contract_default_resolves_per_chain() -> crate::Result<()> {
    let cfg = FitConfig::default();
    assert_eq!(cfg.quote_selection, QuoteSelection::ContractDefault);
    let engine = Engine::new(cfg)?;
    for (name, expected) in [
        ("ext_bimodal_event", QuoteSelection::All),
        ("syn_futures_style_margin", QuoteSelection::OtmOnly),
        ("syn_american_discrete_div", QuoteSelection::All),
        ("ext_limit_up_fut", QuoteSelection::OtmOnly),
        ("syn_crypto_inverse_pure", QuoteSelection::OtmOnly),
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
    let view = curved.interpolate_expiry(0.375)?;
    let direct = view.european_price(Call, x * view.forward())? / view.prepaid_forward().unwrap();
    assert_abs_diff_eq!(direct, expected, epsilon = 1e-12);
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
    let first = fit.view().curve(0).clone();
    let mut second = first.clone();
    for piece in &mut second.pieces {
        piece[0] -= 1e-12;
    }
    Ok(Surface::from_test_fit(
        FittedSurface::new(
            SplineSolution {
                slices: [first, second]
                    .map(|curve| ExpirySpline {
                        curve,
                        width: 0.1,
                        quoted_strike_range: None,
                    })
                    .into(),
            },
            fit.view().carry().clone(),
            fit.spec(),
            fit.view().resolved_quote_selection().to_vec(),
            1e-10,
        ),
        fit.view().pricing.min_tree_steps,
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
    for steps in [75, 200, 201] {
        let mut config = FitConfig::default();
        config.american.min_tree_steps = steps;
        let fit = Engine::new(config)?.fit(&chain)?;
        let audit = audit_surface(&fit.surface, Some(&chain), 1e-6, 1e-3)?;
        let metrics = score_quotes(&fit.surface, &chain, 1e-4)?;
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
        let mut cache = TerminalPrices::default();
        let mut checked = 0;
        for expiry in listed_expiries(fit.surface.view()).skip(3) {
            checked += 1;
            let scoring = expiry.pricer();
            for kind in [Call, Put] {
                for resolution in [75, 200, 201] {
                    let pricer = expiry.pricer().with_min_tree_steps(resolution)?;
                    for k in [1., 77.2, expiry.forward(), 500.] {
                        let cached = pricer.normalized().audit_price(kind, k, Some(&mut cache))?;
                        assert_eq!(cached.value().to_bits(), pricer.price(kind, k)?.to_bits());
                    }
                }
                let expected = scoring.price(kind, 95.)?;
                let uncached_score = scoring.log_moneyness().scoring_price(kind, 95., None)?;
                let uncached_audit = scoring.normalized().audit_price(kind, 95., None)?;
                assert_eq!(uncached_score.value(), expected);
                assert_eq!(uncached_audit.value(), expected);
                // A fresh strike exercises both cache misses before audit stores it.
                let scored = scoring
                    .log_moneyness()
                    .scoring_price(kind, 95., Some(&cache))?;
                let audited = scoring
                    .normalized()
                    .audit_price(kind, 95., Some(&mut cache))?;
                assert_eq!(scored.value(), expected);
                assert_eq!(audited.value(), expected);
                let scored = scoring.scoring_price(kind, 77.2, Some(&cache))?;
                assert_eq!(
                    scored.value().to_bits(),
                    scoring.price(kind, 77.2)?.to_bits()
                );
            }
        }
        assert!(checked > 0);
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
fn zero_premium_margined_futures_still_verify_on_the_second_update() -> crate::Result<()> {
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
    let mut cfg = FitConfig::default();
    cfg.american.min_tree_steps = 2;
    cfg.american.max_iterations = 2;
    let fit = unfold_with(&margined, &cfg)?;
    let pricer = fit.surface.expiry(0).unwrap().pricer();
    for quote in &margined.expiries[0].quotes {
        assert_eq!(
            pricer.early_exercise_premium(quote.kind, quote.strike)?,
            0.0
        );
    }
    assert_eq!(fit.diagnostics.american_iterations, 2);
    Ok(())
}

// Propagate value and two analytic derivatives through each affine blend
// of de Boor's triangle. This does not use the production basis recursion,
// derivative controls, interval lookup or power-series conversion.
fn de_boor(t: &[f64], prices: &[f64], span: usize, x: f64) -> [f64; 3] {
    let mut d: [[f64; 3]; 4] = array::from_fn(|i| [prices[span + i], 0., 0.]);
    for level in 1..=3 {
        for i in (level..=3).rev() {
            let left = t[span + i];
            let h = t[span + i + 4 - level] - left;
            let u = (x - left) / h;
            let a = d[i - 1];
            let b = d[i];
            d[i] = array::from_fn(|k| {
                let delta = if k == 0 {
                    0.
                } else {
                    k as f64 * (b[k - 1] - a[k - 1]) / h
                };
                (1. - u) * a[k] + u * b[k] + delta
            });
        }
    }
    d[3]
}

#[test]
fn local_polynomials_match_de_boor_and_both_analytic_wings() -> crate::Result<()> {
    let knots = [0.47, 0.6, 0.73, 0.81, 0.95, 1.01, 1.08, 1.24, 1.35, 1.8];
    let (power, rate) = (3.5, 4.);
    let mut qp = Qp::default();
    let basis = Basis::new(&mut qp, knots.to_vec(), power, rate);
    basis.regularize(&mut qp, &LocalWidth::flat(0.35), 1., 1.);
    let solution = qp.probe(vec![(Row::constant(0.13) - basis.call(1.), 1.)])?;
    let curve = basis.solve(&solution);
    let (l, r) = (knots[0], knots[knots.len() - 1]);
    let t = [&[l; 3][..], &knots, &[r; 3]].concat();
    let check = |x, expected: [f64; 3]| {
        let [price, slope, density] = expected;
        assert_abs_diff_eq!(basis.call(x).eval(&solution), price, epsilon = 1e-12);
        assert_abs_diff_eq!(curve.call(x), price, epsilon = 1e-12);
        assert_abs_diff_eq!(curve.slope(x), slope, epsilon = 1e-11);
        assert_abs_diff_eq!(curve.density(x), density, epsilon = 1e-10);
    };
    for (i, p) in knots.windows(2).enumerate() {
        // Check both representations at each shared knot.
        for x in [p[0], 0.25 * p[0] + 0.75 * p[1], p[1]] {
            check(x, de_boor(&t, curve.controls(), i, x));
        }
    }
    let put = curve.call(l) - (1. - l);
    let call = curve.call(r);
    assert!(put > 0. && call > 0.);
    for x in [0.5 * l, l] {
        let value = put * (x / l).powf(power);
        check(
            x,
            [
                1. - x + value,
                -1. + power * value / x,
                power * (power - 1.) * value / (x * x),
            ],
        );
    }
    for x in [r, r + 0.5] {
        let value = call * (-rate * (x - r)).exp();
        check(x, [value, -rate * value, rate * rate * value]);
    }
    Ok(())
}

#[test]
fn banded_probe_matches_explicit_huber_in_either_order() -> crate::Result<()> {
    let problem = || {
        let mut qp = Qp::default();
        let knots = vec![0.55, 0.67, 0.8, 0.91, 0.95, 1., 1.06, 1.14, 1.32, 1.5, 1.85];
        let basis = Basis::new(&mut qp, knots, 4., 5.);
        // Curvature couples all five diagonals. Conflicting call and put
        // prices at the forward force quadratic and saturated residuals.
        basis.regularize(&mut qp, &LocalWidth::flat(0.25), 1., 0.002);
        let mut losses = vec![];
        for (x, bid, ask) in [
            (0.82, 19., 21.),
            (1., 11., 12.),
            (1., 8., 9.),
            (1.13, 35., 36.),
            (1.26, 2., 3.),
        ] {
            let price = basis.call(x) * 100.;
            losses.push((Row::constant(bid) - price.clone(), 1.));
            losses.push((price.clone() - Row::constant(ask), 1.));
            let mid = price - Row::constant((bid + ask) / 2.);
            losses.push((mid.clone(), 0.5));
            losses.push((mid * (-1.), 0.5));
        }
        (qp, basis, losses)
    };
    let (mut reference, basis, losses) = problem();
    for (r, w) in losses {
        // Independent primal epigraph: min_u w (u²/2 + max(r-u,0)).
        let u = reference.var();
        let v = reference.var();
        reference.le(Row::default(), v.clone());
        reference.le(r - u.clone(), v.clone());
        reference.penalty(u, w / 2.);
        reference.cost(&v, w);
    }
    let expected = basis.solve(&reference.solve(1e-10)?.0);
    for reverse in [false, true] {
        let (qp, basis, mut losses) = problem();
        if reverse {
            losses.reverse();
        }
        let actual = basis.solve(&qp.probe(losses)?);
        for i in 0..=40 {
            let x = 0.5 + f64::from(i) / 25.;
            assert_abs_diff_eq!(actual.call(x), expected.call(x), epsilon = 1e-5);
        }
    }
    Ok(())
}

#[test]
fn exercise_covered_bid_cannot_hide_a_conflicting_ask() -> crate::Result<()> {
    // A crossed parity interval remains crossed when the *other* bid
    // disappears into exercise. Mirror the conflict so the estimated
    // forward stays close to 100 and both bids cross the exercise floor.
    let tick = 0.01;
    let fit = |bid: f64| -> crate::Result<_> {
        let mut quotes = vec![
            Quote::call(95., bid, 5.02),
            Quote::put(95., 1., 1.02),
            Quote::put(105., bid, 5.02),
            Quote::call(105., 1., 1.02),
        ];
        for k in [85., 90., 100., 110., 115.] {
            let price = |side| black_price(side, 100., k, 0.25, 0.2, 1.);
            let call = price(Call);
            let put = price(Put);
            quotes.push(Quote::call(k, call - tick, call + tick));
            quotes.push(Quote::put(k, put - tick, put + tick));
        }
        let mut expiry = ExpiryQuotes::new(0.25, quotes);
        expiry.public_forward = Some(100.);
        let chain = OptionChain::new(
            ContractSpec::linear_futures(American, FuturesStyle),
            tick,
            vec![expiry],
        );
        let cfg = FitConfig {
            quote_selection: QuoteSelection::All,
            ..FitConfig::default()
        };
        let fit = unfold_with(&chain, &cfg)?;
        let expiry = fit.surface.expiry(0).unwrap();
        assert!((expiry.forward() - 100.).abs() < (bid - 5.).abs());
        Ok([
            expiry.price(Put, 95.)?,
            expiry.price(Call, 100.)?,
            expiry.price(Call, 105.)?,
        ])
    };
    let left = fit(5. - tick / 5.)?;
    let right = fit(5. + tick / 5.)?;
    for (a, b) in left.into_iter().zip(right) {
        assert_abs_diff_eq!(a, b, epsilon = tick);
    }
    Ok(())
}

fn selected_futures(expiries: Vec<ExpiryQuotes>) -> crate::Result<Vec<ExpiryObservations>> {
    let chain = OptionChain::new(
        ContractSpec::linear_futures(crate::ExerciseStyle::European, FuturesStyle),
        0.04,
        expiries,
    );
    let prepared = chain.prepare()?;
    let cfg = FitConfig::default();
    let carry = ParitySolver::new(&cfg.carry).estimate(&prepared)?;
    observations(
        &prepared,
        &carry,
        crate::QuoteSelection::OtmOnly,
        &vec![ResolvedQuoteSelection::OtmOnly; prepared.expiries.len()],
        &SplineConfig {
            noise_floor_vp: 0.,
            ..cfg.spline
        },
    )
}

#[test]
fn deferred_midpoint_and_ask_losses_match_the_full_problem() -> crate::Result<()> {
    let mut expiry = ExpiryQuotes::new(
        0.25,
        vec![
            Quote::call(100., 3.97, 4.03),
            Quote::ask_only(Call, 105., 4.10),
        ],
    );
    expiry.public_forward = Some(100.);
    let quotes = selected_futures(vec![expiry])?;
    let probe = EuropeanCall::from_normalized(NormalizedCall::new(0.04), 100.);
    // Start on the midpoint and below the ask. A competing observation
    // then pulls the common price through both loss boundaries.
    // The quadratic pulls with slope 100. The saturated midpoint pushes
    // back by 20 on either side, and the ask adds 25 only on the high side.
    for (target, expected) in [(3., 3.2), (4., 4.), (5., 4.55)] {
        let mut qp = Qp::default();
        let price = qp.var();
        qp.penalty(price.clone() - Row::constant(target), 50.);
        let mut pending = vec![];
        for quote in &quotes[0].rows {
            quote.loss(&mut qp, &mut pending, price.clone(), probe, 1.);
        }
        let deferred = loop {
            let (solution, _) = qp.solve(1e-10)?;
            if expand_outside(&mut qp, &mut pending, &solution, 0, GUARD) == 0 {
                break price.eval(&solution);
            }
        };
        // Independent eager objective. Midpoint noise combines the 3-cent
        // half-spread and 4-cent tick. The ask only has the tick.
        let mut full = Qp::default();
        let x = full.var();
        full.penalty(x.clone() - Row::constant(target), 50.);
        let residual = (x.clone() - Row::constant(4.)) * 20.;
        full.penalty(residual.clone(), 0.5);
        full.expand(&residual, 1.);
        full.hinge((x.clone() - Row::constant(4.10)) * 25., 1.);
        let (solution, _) = full.solve(1e-10)?;
        assert_abs_diff_eq!(deferred, x.eval(&solution), epsilon = 1e-6);
        assert_abs_diff_eq!(deferred, expected, epsilon = 1e-6);
    }
    Ok(())
}

#[test]
fn guarded_and_sparse_retries_count_only_crossings_and_match_eager_losses() -> crate::Result<()> {
    // A mandatory move leaves the midpoint just inside its quadratic
    // band and the ask just inactive. The accepted point is farther inside.
    for (trial, calendar, crossings, guard) in [
        ([0., 2.], 1, 0, GUARD),
        ([0.025, 2.], 0, 1, GUARD),
        ([0., 2.], 1, 0, 0.),
        ([0.025, 2.], 0, 1, 0.),
    ] {
        let mut qp = Qp::default();
        let x = qp.var();
        let y = qp.var();
        let movement = x.clone() + Row::fixed_step(0.25);
        let mid = movement.clone() + Row::constant(0.72);
        let ask = movement - Row::constant(0.27);
        qp.penalty(mid.clone(), 0.5);
        qp.penalty(y.clone() - Row::constant(2.), 2.);
        let mut eager = qp.clone();
        eager.expand(&mid, 1.);
        eager.hinge(ask.clone(), 1.);
        let mut pending = vec![
            PendingLoss::Quadratic {
                row: mid,
                weight: 1.,
            },
            PendingLoss::Inactive {
                row: ask,
                weight: 1.,
            },
        ];
        // A near miss alone must leave both losses deferred. Moving by
        // 0.025 then crosses only the ask and still counts as one crossing.
        assert_eq!(
            expand_outside(&mut qp, &mut pending, &[0., 2.], 0, guard),
            0
        );
        assert_eq!(
            expand_outside(&mut qp, &mut pending, &trial, calendar, guard),
            crossings
        );
        // The next solve crosses both nearby boundaries. Guarded retries
        // have covered both, sparse retries owe every remaining crossing.
        for problem in [&mut qp, &mut eager] {
            problem.le(y.clone(), x.clone());
        }
        let (mut actual, _) = qp.solve(1e-10)?;
        assert!(x.eval(&actual) > 0.03, "{actual:?}");
        let remaining = expand_outside(&mut qp, &mut pending, &actual, 0, guard);
        assert_eq!(remaining, if guard == 0. { 2 - crossings } else { 0 });
        if remaining > 0 {
            actual = qp.solve(1e-10)?.0;
        }
        let (expected, _) = eager.solve(1e-10)?;
        assert_abs_diff_eq!(x.eval(&actual), x.eval(&expected), epsilon = 1e-7);
        assert_abs_diff_eq!(
            qp.regularizer()(&actual),
            eager.regularizer()(&expected),
            epsilon = 1e-7
        );
        assert_abs_diff_eq!(
            qp.directional_derivative(&actual),
            eager.directional_derivative(&expected),
            epsilon = 1e-7
        );
        assert_eq!(expand_outside(&mut qp, &mut pending, &actual, 0, guard), 0);
    }
    Ok(())
}

#[test]
fn shifting_tree_variance_preserves_spline_prices() {
    let mut chain = load_fixture("syn_american_discrete_div");
    chain.expiries.truncate(3);
    let basis = Basis::new(&mut Qp::default(), vec![0.5, 0.8, 1., 1.2, 1.5], 3., 5.);
    let controls = [0.01, 0.05, 0.11].map(|c| [0.001, c, 0.002]);
    let curves = controls.iter().map(|c| basis.solve(c)).collect();
    let surface = Surface::from_test_curves(&chain, curves, 1e-9);
    let (data, steps) = surface.into_test_fit();
    let surface = Candidate::from_fit(data, steps);
    let (times, vars) = surface.pricing().atm_var_schedule(2).unwrap();
    let (times, mut expected) = (times.to_vec(), vars.to_vec());
    expected[2] += 0.005;
    let call = normalized_call_from_w(1., expected[2]);
    let shifted = surface.shift_clock(1, NormalizedCall::new(call));
    let (knots, vars) = shifted.pricing().atm_var_schedule(2).unwrap();
    assert_eq!(knots, times);
    assert_abs_diff_eq!(vars, expected.as_slice(), epsilon = 1e-10);
    let solution = shifted.into_solution();
    for (j, c) in controls.iter().enumerate() {
        let curve = &solution.slices[j].curve;
        let probe = Basis::probe_like(&mut Qp::default(), curve);
        for x in [0.4, 0.9, 1., 1.7] {
            let price = basis.call(x).eval(c);
            assert_abs_diff_eq!(curve.call(x), price, epsilon = 1e-12);
            assert_abs_diff_eq!(probe.call(x).eval(c), price, epsilon = 1e-12);
        }
    }
}
