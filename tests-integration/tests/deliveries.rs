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
use unfold_core::ErrorKind;
use unfold_core::ExerciseStyle::European;
use unfold_core::ExpiryQuotes;
use unfold_core::OptionChain;
use unfold_core::OptionKind::Call;
use unfold_core::PremiumStyle::FuturesStyle;
use unfold_core::PremiumStyle::Upfront;
use unfold_core::Quote;
use unfold_core::Result;
use unfold_core::audit_surface;
use unfold_core::unfold;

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

fn chain() -> OptionChain {
    OptionChain::new(
        ContractSpec::linear_futures(European, FuturesStyle),
        0.01,
        vec![
            expiry(0.25, 100.0, 3.0, None),
            expiry(0.50, 100.0, 1.5, None),
        ],
    )
}

#[test]
fn independent_deliveries_allow_decreasing_calls() -> Result<()> {
    let mut input = chain();
    assert!(
        serde_json::to_value(&input).unwrap()["expiries"][0]
            .get("delivery")
            .is_none()
    );
    let fit = unfold(&input)?;
    let report = fit.audit.unwrap();
    assert!(report.passed);
    let calendar = report.calendar.unwrap();
    assert_eq!((calendar.passed, calendar.max_violation), (None, None));
    assert_eq!((calendar.checked_pairs, calendar.skipped_pairs), (0, 1));
    let json = serde_json::to_value(calendar).unwrap();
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
    let calendar = fit.audit.unwrap().calendar.unwrap();
    assert_eq!(calendar.passed, Some(true));
    assert_eq!((calendar.checked_pairs, calendar.skipped_pairs), (1, 0));
    let price = |j| fit.surface.expiry(j).unwrap().price(Call, 100.0);
    assert!(price(0)? <= price(1)? + 1e-4);
    Ok(())
}

#[test]
fn unquoted_atm_is_close_to_standalone() -> Result<()> {
    let mut input = chain();
    input.expiries[1].quotes.retain(|q| q.strike != 100.0);
    let joint = unfold(&input)?
        .surface
        .expiry(1)
        .unwrap()
        .price(Call, 100.0)?;
    input.expiries.remove(0);
    let single = unfold(&input)?
        .surface
        .expiry(0)
        .unwrap()
        .price(Call, 100.0)?;
    assert!(
        (joint - single).abs() < input.tick,
        "joint {joint}, standalone {single}"
    );
    Ok(())
}

#[test]
fn each_delivery_needs_carry_and_iv_observations() -> Result<()> {
    let mut input = chain();
    input.expiries[1].quotes.retain(|q| q.kind == Call);
    let err = unfold(&input).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::InsufficientQuotes);
    assert!(format!("{err:?}").contains("0.5"));
    input.expiries[1].delivery = Some("far".into());
    let err = unfold(&input).unwrap_err();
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
    let err = unfold(&input).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::InsufficientQuotes);
    assert!(format!("{err:?}").contains("far") && format!("{err:?}").contains("implied"));
    Ok(())
}

#[test]
fn interleaved_deliveries_compare_only_a_to_a() -> Result<()> {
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
    assert_eq!(s.expiry(1).unwrap().delivery(), Some("B"));
    let report = audit_surface(s, None, 1e-6, 0.0)?;
    let check = report.calendar.unwrap();
    assert_eq!((check.checked_pairs, check.skipped_pairs), (1, 2));
    assert_eq!(check.passed, Some(true));
    assert!(report.passed);
    let price = |j, x| {
        s.expiry(j)
            .unwrap()
            .pricer()
            .normalized()
            .european_price(Call, x)
    };
    assert!(price(0, 1.0)? > price(1, 1.0)? + 0.005);
    for x in [0.01, 0.4, 0.95, 1.0, 1.05, 1.6, 5.0] {
        assert!(price(0, x)? <= price(2, x)? + check.tolerance);
    }
    Ok(())
}

#[test]
fn one_anchor_supports_different_discounts_on_one_delivery() -> Result<()> {
    let mut input = chain();
    input.spec = ContractSpec::linear_futures(European, Upfront);
    for e in &mut input.expiries {
        e.delivery = Some("A".into());
        e.quotes.retain(|q| q.kind == Call);
    }
    input.expiries[1].public_forward = Some(100.0);
    let fit = unfold(&input)?;
    let carry = fit.surface.carry();
    let d = carry.discount_factors().unwrap();
    assert!(d[0] > d[1]);
    assert_eq!(carry.forwards()[0], carry.forwards()[1]);
    assert!((carry.forwards()[0] - 100.0).abs() < 1e-6);
    Ok(())
}

#[test]
fn delivery_requires_futures_and_a_nonblank_id() {
    let mut input = chain();
    for (spec, id) in [
        (input.spec, " \t"),
        (ContractSpec::linear_spot(European), "A"),
        (ContractSpec::inverse_spot(), "A"),
    ] {
        input.spec = spec;
        input.expiries[0].delivery = Some(id.into());
        let err = input.validate().unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidInput);
        assert!(format!("{err:?}").contains("delivery"));
    }
}
