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

use approx::assert_abs_diff_eq;
use tests_integration::reference_call;
use unfold_core::ExerciseStyle::*;
use unfold_core::OptionKind::*;
use unfold_core::PremiumStyle::*;
use unfold_core::*;

fn direct() -> FitConfig {
    let mut cfg = FitConfig::default();
    cfg.american.solver = AmericanSolver::Direct;
    cfg
}

// A two-component mixture with mean 100.
fn skewed(spec: ContractSpec) -> OptionChain {
    let unit = if spec.is_inverse() { 100. } else { 1. };
    let expiry = |t| {
        let mut quotes = Vec::new();
        for k in (50..=140).step_by(3).map(f64::from) {
            let call = 13. * reference_call(k / 65., 0.45 * 0.45 * t)
                + 87. * reference_call(k / 108.75, 0.18 * 0.18 * t);
            let put = call + k - 100.;
            let width = 0.01 + 0.01 * call.min(put);
            quotes.push(Quote::call(k, (call - width) / unit, (call + width) / unit));
            quotes.push(Quote::put(k, (put - width) / unit, (put + width) / unit));
        }
        let mut e = ExpiryQuotes::new(t, quotes);
        e.delivery = spec.is_futures().then(|| "A".into());
        e
    };
    OptionChain::new(spec, 0.01 / unit, vec![expiry(0.5), expiry(0.75)])
}

#[test]
fn solver_choice_validation_european_invariance_and_spot_rejection() -> Result<()> {
    let default = FitConfig::default();
    assert_eq!(default.american.solver, AmericanSolver::Stripped);
    for mut cfg in [default, direct()] {
        cfg.american.min_tree_steps = 2;
        Engine::new(cfg.clone())?;
        cfg.american.min_tree_steps = 1;
        assert!(matches!(Engine::new(cfg), Err(e) if e.kind() == ErrorKind::InvalidInput));
    }
    let linear = ContractSpec::linear_futures(European, FuturesStyle);
    for spec in [linear, ContractSpec::inverse_spot()] {
        let chain = skewed(spec);
        let base = unfold(&chain)?;
        let fit = unfold_with(&chain, &direct())?;
        assert_eq!(fit.surface.to_snapshot(), base.surface.to_snapshot());
        assert_eq!(fit.diagnostics.quote_fit, base.diagnostics.quote_fit);
        assert_eq!(fit.diagnostics.american_iterations, 0);
    }
    let spot = skewed(ContractSpec::linear_spot(American));
    spot.validate()?;
    assert!(matches!(unfold_with(&spot, &direct()), Err(e) if e.kind() == ErrorKind::InvalidInput));
    Ok(())
}

// Independent American binomial rollback. Futures have zero drift even at negative rates.
fn upfront(rate: f64, middle: (&str, f64, f64)) -> OptionChain {
    const DT: f64 = 1. / 800.;
    let up = (0.09 * DT.sqrt()).exp();
    let p = 1. / (1. + up);
    let outer = ("A", 100., rate);
    let expiry = |(delivery, level, r): (&str, f64, f64), steps: usize| {
        let discount = (-r * DT).exp();
        let mut quotes = Vec::new();
        for k in (-8..=8).map(|i| level + 2. * f64::from(i)) {
            for (kind, sign) in [(Call, 1.), (Put, -1.)] {
                let mut v = vec![0.; steps + 2];
                for n in (0..=steps).rev() {
                    let mut future = level * up.powi(-(n as i32));
                    for i in 0..=n {
                        let hold = discount * ((1. - p) * v[i] + p * v[i + 1]);
                        v[i] = hold.max(sign * (future - k));
                        future *= up * up;
                    }
                }
                let mut q = Quote::ask_only(kind, k, v[0] + 0.03);
                q.bid = (v[0] > 0.03).then_some(v[0] - 0.03);
                quotes.push(q);
            }
        }
        let mut e = ExpiryQuotes::new(steps as f64 * DT, quotes);
        e.delivery = Some(delivery.into());
        e
    };
    let expiries = vec![expiry(outer, 200), expiry(middle, 300), expiry(outer, 400)];
    let spec = ContractSpec::linear_futures(American, Upfront);
    OptionChain::new(spec, 0.01, expiries)
}

fn check_audit(fit: &Fit) {
    let audit = fit.audit.as_ref().unwrap();
    assert!(audit.passed, "{audit:?}");
    assert_eq!(audit.calendar.unwrap().passed, Some(true));
    assert!(fit.diagnostics.american_iterations > 0);
}

#[test]
fn interleaved_futures_preserve_carry_and_prices_under_quote_permutation() -> Result<()> {
    let mut chain = upfront(0.03, ("B", 120., 0.03));
    let fit = unfold_with(&chain, &direct())?;
    check_audit(&fit);
    let calendar = fit.audit.unwrap().calendar.unwrap();
    assert_eq!((calendar.checked_pairs, calendar.skipped_pairs), (1, 2));
    let score = fit.diagnostics.quote_fit;
    assert!(score.inside_spread_pct >= 95. && score.within_one_tick_pct >= 99.);
    for e in &mut chain.expiries {
        e.quotes.reverse();
    }
    let reversed = unfold_with(&chain, &direct())?;
    for (j, level) in [100., 120., 100.].into_iter().enumerate() {
        let a = fit.surface.expiry(j).unwrap();
        let b = reversed.surface.expiry(j).unwrap();
        assert_abs_diff_eq!(a.forward(), level, epsilon = chain.tick);
        assert_abs_diff_eq!(a.forward(), b.forward(), epsilon = 1e-7);
        let d = a.discount_factor().unwrap();
        let expected = (-0.03 * chain.expiries[j].maturity).exp();
        assert_abs_diff_eq!(d, b.discount_factor().unwrap(), epsilon = 1e-7);
        for q in &chain.expiries[j].quotes {
            assert!(((d - expected) * (level - q.strike)).abs() <= chain.tick);
            let sign = if q.kind == Call { 1. } else { -1. };
            let price = a.price(q.kind, q.strike)?;
            assert!(price >= (sign * (a.forward() - q.strike)).max(0.) - 1e-10);
            assert_abs_diff_eq!(price, b.price(q.kind, q.strike)?, epsilon = 1e-6);
        }
    }
    chain.expiries[1].quotes.retain(|q| q.kind == Call);
    chain.spot_ref = Some(120.05);
    for published in [None, Some(120.02)] {
        chain.expiries[1].public_forward = published;
        let fixed = unfold_with(&chain, &direct())?;
        let f = fixed.surface.expiry(1).unwrap().forward();
        assert_abs_diff_eq!(f, published.unwrap_or(120.05), epsilon = 1e-9);
    }
    Ok(())
}

#[test]
fn paired_expiry_moves_the_shared_forward_despite_a_published_calls_only_expiry() -> Result<()> {
    let expiry = |t, published: bool| {
        let mut quotes = Vec::new();
        for k in (90..=110).step_by(2).map(f64::from) {
            let call = 100. * reference_call(k / 100., 0.04 * t);
            quotes.push(Quote::call(k, call - 0.05, call + 0.05));
            if !published {
                let put = call + k - 100.;
                quotes.push(Quote::put(k, put - 0.05, put + 0.05));
            }
        }
        let mut e = ExpiryQuotes::new(t, quotes);
        e.delivery = Some("A".into());
        e.public_forward = published.then_some(100.08);
        e
    };
    let spec = ContractSpec::linear_futures(European, Upfront);
    let mut chain = OptionChain::new(spec, 0.01, vec![expiry(0.25, false), expiry(0.375, true)]);
    let cfg = direct();
    let european = unfold_with(&chain, &cfg)?;
    let baseline = european.surface.carry().forwards()[0];
    assert!(baseline > 100. + 2. * chain.tick, "{baseline}");

    chain.spec = ContractSpec::linear_futures(American, Upfront);
    let fit = unfold_with(&chain, &cfg)?;
    check_audit(&fit);
    let carry = fit.surface.carry();
    let f = carry.forwards();
    assert_abs_diff_eq!(f[0], 100., epsilon = 2. * chain.tick);
    assert_eq!(f[0], f[1]);
    let d = carry.discount_factors().unwrap();
    assert!(
        1. >= d[0] && d[0] >= d[1] && d[1] >= (-0.06_f64 * 0.375).exp(),
        "{d:?}"
    );
    Ok(())
}

#[test]
fn negative_rate_futures_respect_allow_negative_rates() -> Result<()> {
    for (rate, id, level) in [(-0.03, "A", 100.), (0.03, "B", 120.)] {
        let chain = upfront(rate, (id, level, -0.03));
        for allowed in [false, true] {
            let mut cfg = direct();
            cfg.carry.allow_negative_rates = allowed;
            let fit = unfold_with(&chain, &cfg)?;
            check_audit(&fit);
            let d = fit.surface.carry().discount_factors().unwrap();
            if allowed {
                assert!(
                    d[1] > 1. && (rate > 0. || d.iter().all(|&x| x > 1.)),
                    "{d:?}"
                );
            } else {
                assert!(d[0] <= 1. && d[1] <= d[0] && d[2] <= d[1], "{d:?}");
            }
        }
    }
    Ok(())
}

#[test]
fn anchoring_recovers_missing_put_prices() -> Result<()> {
    let mut cfg = direct();
    cfg.spline.anchor_weight = 1e4;
    let engine = Engine::new(cfg)?;
    let mut chain = skewed(ContractSpec::linear_futures(American, FuturesStyle));
    let clean = engine.fit(&chain)?;
    check_audit(&clean);
    let front = clean.surface.expiry(0).unwrap();
    chain.expiries[0].quotes.retain(|q| q.strike >= 86.);
    let plain = engine.fit(&chain)?;
    let anchored = engine.fit_anchored(&chain, &clean.surface)?;
    check_audit(&anchored);
    let target = front.price(Put, 65.)?;
    let plain_price = plain.surface.expiry(0).unwrap().price(Put, 65.)?;
    let anchored_price = anchored.surface.expiry(0).unwrap().price(Put, 65.)?;
    assert!((anchored_price - target).abs() + chain.tick < (plain_price - target).abs());
    Ok(())
}

#[test]
fn direct_fails_when_iteration_budget_runs_out() -> Result<()> {
    let chain = skewed(ContractSpec::linear_futures(American, FuturesStyle));
    let mut cfg = direct();
    cfg.american.max_iterations = 1;
    assert!(matches!(unfold_with(&chain, &cfg), Err(e) if e.kind() == ErrorKind::SolverFailure));
    unfold_with(&chain, &direct())?;
    Ok(())
}

#[test]
fn bounded_left_tail_respects_put_asks_through_the_first_live_bid() -> Result<()> {
    // #147. A shifted lognormal with floor 75 makes the left wing narrower than ATM.
    let tick = 0.05;
    let mut quotes = Vec::new();
    for k in (20..=92).map(|i| 2.5 * f64::from(i)) {
        let price = if k <= 75. {
            0.
        } else {
            25. * reference_call((k - 75.) / 25., 0.9 * 0.9) - (100. - k).max(0.)
        };
        let kind = if k < 100. { Put } else { Call };
        let mut q = Quote::ask_only(kind, k, price + 2. * tick);
        q.bid = (price > 2.5 * tick).then_some(price - 2. * tick);
        quotes.push(q);
    }
    let mut expiry = ExpiryQuotes::new(0.25, quotes);
    expiry.public_forward = Some(100.);
    let spec = ContractSpec::linear_futures(American, FuturesStyle);
    let chain = OptionChain::new(spec, tick, vec![expiry]);
    let fit = unfold_with(&chain, &direct())?;
    assert!(fit.audit.unwrap().passed);
    let front = fit.surface.expiry(0).unwrap();
    let puts = &chain.expiries[0].quotes;
    let first = puts
        .iter()
        .position(|q| q.kind == Put && q.bid.is_some())
        .unwrap();
    assert!(first > 0);
    let last_ask = &puts[first - 1];
    let atm = front.total_variance(100.)?.unwrap();
    let flat_put = 100. * reference_call(last_ask.strike / 100., atm) + last_ask.strike - 100.;
    assert!(flat_put > last_ask.ask.unwrap());
    for q in &puts[..=first] {
        let price = front.price(Put, q.strike)?;
        assert!(
            price <= q.ask.unwrap(),
            "K={} price {price}, ask {:?}",
            q.strike,
            q.ask
        );
    }
    Ok(())
}

#[test]
fn zero_refinements_leaves_calendar_crossings_for_the_audit() -> Result<()> {
    let mut chain = skewed(ContractSpec::linear_futures(American, FuturesStyle));
    let [near, far] = chain.expiries.as_mut_slice() else {
        unreachable!()
    };
    std::mem::swap(&mut near.quotes, &mut far.quotes);
    for (limit, passed) in [(0, false), (direct().spline.max_cal_refinements, true)] {
        let mut cfg = direct();
        cfg.spline.max_cal_refinements = limit;
        let fit = unfold_with(&chain, &cfg)?;
        let audit = audit_surface(&fit.surface, Some(&chain), 1e-7, 0.)?;
        assert_eq!(audit.calendar.unwrap().passed, Some(passed));
    }
    Ok(())
}
