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

//! Delivery-level carry, smile and calendar regressions.

use tests_integration::reference_call;
use unfold_core::CarrySource;
use unfold_core::ContractSpec;
use unfold_core::Engine;
use unfold_core::ErrorKind;
use unfold_core::ExerciseStyle::European;
use unfold_core::ExpiryQuotes;
use unfold_core::FitConfig;
use unfold_core::OptionChain;
use unfold_core::OptionKind::Call;
use unfold_core::PremiumStyle::FuturesStyle;
use unfold_core::PremiumStyle::Upfront;
use unfold_core::Quote;
use unfold_core::Surface;
use unfold_core::audit_surface;
use unfold_core::evaluate_quote_fit;
use unfold_core::unfold;

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

fn expiry(t: f64, f: f64, atm: f64, delivery: Option<&str>) -> ExpiryQuotes {
    let s = atm * (2.0 * std::f64::consts::PI).sqrt() / f;
    let mut quotes = Vec::new();
    for offset in -4..=4 {
        let k = f + 2.0 * f64::from(offset);
        let call = if offset == 0 {
            atm
        } else {
            f * reference_call(k / f, s * s)
        };
        let put = call - (f - k);
        quotes.push(Quote::call(k, (call - 0.01).max(0.001), call + 0.01));
        quotes.push(Quote::put(k, (put - 0.01).max(0.001), put + 0.01));
    }
    let mut e = ExpiryQuotes::new(t, quotes);
    e.delivery = delivery.map(str::to_owned);
    e
}

fn daily(expiries: Vec<ExpiryQuotes>) -> OptionChain {
    OptionChain::new(
        ContractSpec::linear_futures(European, FuturesStyle),
        0.01,
        expiries,
    )
}

fn chain() -> OptionChain {
    daily(vec![
        expiry(0.25, 100.0, 3.0, None),
        expiry(0.50, 100.0, 1.5, None),
    ])
}

fn atm_call(surface: &Surface, j: usize) -> TestResult<f64> {
    Ok(surface
        .expiry(j)
        .ok_or("missing expiry")?
        .price(Call, 100.0)?)
}

#[test]
fn independent_deliveries_allow_decreasing_calls() -> TestResult {
    let mut input = chain();
    assert!(
        serde_json::to_value(&input)?["expiries"][0]
            .get("delivery")
            .is_none()
    );
    let fit = unfold(&input)?;
    let report = fit.audit.ok_or("missing audit")?;
    assert!(report.passed);
    let calendar = report.calendar.ok_or("missing calendar")?;
    assert_eq!((calendar.passed, calendar.max_violation), (None, None));
    assert_eq!((calendar.checked_pairs, calendar.skipped_pairs), (0, 1));
    let json = serde_json::to_value(calendar)?;
    for field in ["passed", "max_violation"] {
        assert_eq!(json.get(field), Some(&serde_json::Value::Null));
    }
    for (e, target) in fit.surface.expiries().zip([3.0, 1.5]) {
        assert_eq!(e.delivery(), None);
        let price = e.price(Call, 100.0)?;
        assert!((price - target).abs() <= 0.010001, "{price}");
    }
    for e in &mut input.expiries {
        e.delivery = Some("A".into());
    }
    let fit = unfold(&input)?;
    let calendar = fit
        .audit
        .ok_or("missing audit")?
        .calendar
        .ok_or("missing calendar")?;
    assert_eq!(calendar.passed, Some(true));
    assert_eq!((calendar.checked_pairs, calendar.skipped_pairs), (1, 0));
    assert!(atm_call(&fit.surface, 0)? <= atm_call(&fit.surface, 1)? + 1e-4);
    Ok(())
}

#[test]
fn unquoted_atm_is_close_to_standalone() -> TestResult {
    let mut input = chain();
    input.expiries[1].quotes.retain(|q| q.strike != 100.0);
    let joint = atm_call(&unfold(&input)?.surface, 1)?;
    input.expiries.remove(0);
    let single = atm_call(&unfold(&input)?.surface, 0)?;
    assert!(
        (joint - single).abs() < input.tick,
        "joint {joint}, standalone {single}"
    );
    Ok(())
}

#[test]
fn each_delivery_needs_carry_and_iv_observations() -> TestResult {
    let mut input = chain();
    input.expiries[1].quotes.retain(|q| q.kind == Call);
    let Err(err) = unfold(&input) else {
        return Err("fit succeeded with missing observations".into());
    };
    assert_eq!(err.kind(), ErrorKind::InsufficientQuotes);
    assert!(format!("{err:?}").contains("0.5"));
    input.expiries[1].delivery = Some("far".into());
    let Err(err) = unfold(&input) else {
        return Err("fit succeeded with missing observations".into());
    };
    assert!(format!("{err:?}").contains("far"));
    input.spot_ref = Some(100.0);
    let fit = unfold(&input)?;
    assert_eq!(fit.surface.carry().forwards()[1], 100.0);
    assert_eq!(fit.surface.carry().sources()[1], CarrySource::SpotReference);
    input.spot_ref = None;
    input.expiries[1].public_forward = Some(100.0);
    for f in [97.0, 103.0] {
        input.expiries[0] = expiry(0.25, f, 3.0, None);
        let fit = unfold(&input)?;
        let forwards = fit.surface.carry().forwards();
        assert!((forwards[0] - f).abs() < 1e-4);
        assert!((forwards[1] - 100.0).abs() < 1e-6, "{forwards:?}");
    }
    for quote in &mut input.expiries[1].quotes {
        quote.bid = None;
    }
    let Err(err) = unfold(&input) else {
        return Err("fit succeeded with missing observations".into());
    };
    assert_eq!(err.kind(), ErrorKind::InsufficientQuotes);
    assert!(format!("{err:?}").contains("far") && format!("{err:?}").contains("implied"));
    Ok(())
}

#[test]
fn interleaved_deliveries_compare_only_a_to_a() -> TestResult {
    let mut input = chain();
    input.expiries[0].delivery = Some("A".into());
    input.expiries[1].delivery = Some("A".into());
    input.expiries.push(expiry(0.375, 110.0, 1.0, Some("B")));
    input.expiries.reverse();
    let fit = unfold(&input)?;
    let s = &fit.surface;
    assert_eq!(
        s.carry().deliveries(),
        &[Some("A".into()), Some("B".into()), Some("A".into())]
    );
    assert_eq!(s.expiry(1).ok_or("missing expiry")?.delivery(), Some("B"));
    let report = audit_surface(s, None, 1e-6, 0.0)?;
    let check = report.calendar.ok_or("missing calendar")?;
    assert_eq!((check.checked_pairs, check.skipped_pairs), (1, 2));
    assert_eq!(check.passed, Some(true));
    assert!(report.passed);
    let price = |j, x| -> TestResult<f64> {
        Ok(s.expiry(j)
            .ok_or("missing expiry")?
            .pricer()
            .normalized()
            .european_price(Call, x)?)
    };
    assert!(price(0, 1.0)? > price(1, 1.0)? + 0.005);
    for x in [0.01, 0.4, 0.95, 1.0, 1.05, 1.6, 5.0] {
        assert!(price(0, x)? <= price(2, x)? + check.tolerance);
    }
    Ok(())
}

#[test]
fn one_anchor_supports_different_discounts_on_one_delivery() -> TestResult {
    let mut input = chain();
    input.spec = ContractSpec::linear_futures(European, Upfront);
    for e in &mut input.expiries {
        e.delivery = Some("A".into());
        e.quotes.retain(|q| q.kind == Call);
    }
    input.expiries[1].public_forward = Some(100.0);
    let fit = unfold(&input)?;
    let carry = fit.surface.carry();
    let d = carry.discount_factors().ok_or("missing discounts")?;
    assert!(d[0] > d[1]);
    assert_eq!(carry.forwards()[0], carry.forwards()[1]);
    assert!((carry.forwards()[0] - 100.0).abs() < 1e-6);
    Ok(())
}

#[test]
fn delivery_requires_futures_and_a_nonblank_id() -> TestResult {
    let mut input = chain();
    for (spec, id) in [
        (input.spec, " \t"),
        (ContractSpec::linear_spot(European), "A"),
        (ContractSpec::inverse_spot(), "A"),
    ] {
        input.spec = spec;
        input.expiries[0].delivery = Some(id.into());
        let Err(err) = input.validate() else {
            return Err("accepted invalid delivery".into());
        };
        assert_eq!(err.kind(), ErrorKind::InvalidInput);
        assert!(format!("{err:?}").contains("delivery"));
    }
    Ok(())
}

#[test]
fn unrelated_price_levels_do_not_reweight_published_forwards() -> TestResult {
    let pair = |t, k, id: &str| {
        let mut e = ExpiryQuotes::new(
            t,
            vec![Quote::call(k, 2.985, 3.015), Quote::put(k, 2.985, 3.015)],
        );
        e.delivery = Some(id.into());
        e
    };
    let forward = |other| -> TestResult<f64> {
        let mut a = pair(0.25, 100.0, "A");
        a.public_forward = Some(100.06);
        let input = daily(vec![a, pair(0.50, other, "B")]);
        Ok(unfold(&input)?.surface.carry().forwards()[0])
    };
    let low = forward(50.0)?;
    let high = forward(200.0)?;
    assert!((low - high).abs() < 1e-5, "{low} vs {high}");
    assert!(low > 100.0 && low <= 100.03 + 1e-5);
    Ok(())
}

fn anchored_engine() -> TestResult<Engine> {
    let mut config = FitConfig::default();
    config.spline.anchor_weight = 100.0;
    Ok(Engine::new(config)?)
}

fn rolled_chain(delivery: Option<&str>) -> OptionChain {
    // Leave room for the previous smile to affect the ATM price.
    let mut rolled = ExpiryQuotes::new(
        0.375,
        vec![Quote::call(100.0, 1.0, 5.0), Quote::put(100.0, 1.0, 5.0)],
    );
    rolled.delivery = delivery.map(str::to_owned);
    daily(vec![rolled])
}

#[test]
fn rolled_delivery_anchors_only_to_its_own_previous_smile() -> TestResult {
    let engine = anchored_engine()?;
    let next = rolled_chain(Some("B"));
    let price = |atm| -> TestResult<f64> {
        let old = daily(vec![
            expiry(0.25, 100.0, atm, Some("A")),
            expiry(0.50, 100.0, 1.5, Some("B")),
        ]);
        let previous = engine.fit(&old)?;
        let fit = engine.fit_anchored(&next, &previous.surface)?;
        atm_call(&fit.surface, 0)
    };
    let low = price(1.5)?;
    let high = price(6.0)?;
    let independent = atm_call(&engine.fit(&next)?.surface, 0)?;
    assert!((low - independent).abs() > next.tick);
    assert!((low - high).abs() < next.tick, "{low} vs {high}");
    Ok(())
}

#[test]
fn unmatched_and_unnamed_deliveries_do_not_borrow_anchors() -> TestResult {
    let engine = anchored_engine()?;
    let mut old = chain();
    old.expiries[1].label = Some("far".into());
    let previous = engine.fit(&old)?;
    let price = |input: &OptionChain| -> TestResult<f64> {
        let fit = engine.fit_anchored(input, &previous.surface)?;
        atm_call(&fit.surface, 0)
    };
    let mut next = rolled_chain(None);
    let independent = atm_call(&engine.fit(&next)?.surface, 0)?;
    assert!((price(&next)? - independent).abs() < 1e-8);
    next.expiries[0].label = Some("far".into());
    let by_label = price(&next)?;
    assert!((by_label - independent).abs() > next.tick);
    next.expiries[0].delivery = Some("C".into());
    assert!((price(&next)? - independent).abs() < 1e-8);
    next.expiries[0].delivery = None;
    next.expiries[0].label = None;
    next.expiries[0].maturity = 0.5 + 5e-13;
    let by_time = price(&next)?;
    let baseline = atm_call(&engine.fit(&next)?.surface, 0)?;
    assert!((by_time - baseline).abs() > next.tick);
    Ok(())
}

#[test]
fn scoring_requires_matching_futures_deliveries() -> TestResult {
    let mut input = chain();
    input.expiries[0].delivery = Some("A".into());
    input.expiries[1].delivery = Some("B".into());
    let fit = unfold(&input)?;
    evaluate_quote_fit(&fit.surface, &input, 0.0)?;
    for e in &mut input.expiries {
        e.delivery = Some("C".into());
    }
    let Err(err) = evaluate_quote_fit(&fit.surface, &input, 0.0) else {
        return Err("scored quotes for a different delivery".into());
    };
    assert_eq!(err.kind(), ErrorKind::InsufficientQuotes);
    Ok(())
}
