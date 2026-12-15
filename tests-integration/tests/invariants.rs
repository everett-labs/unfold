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

//! Refitting after changes of units, input order and delivery grouping.

use std::fs;
use std::path::Path;

use approx::assert_relative_eq;
use serde::Deserialize;
use tests_integration::reference_call;
use unfold_core::ContractSpec;
use unfold_core::ExerciseStyle::American;
use unfold_core::ExerciseStyle::European;
use unfold_core::Expiry;
use unfold_core::ExpiryQuotes;
use unfold_core::Fit;
use unfold_core::FitConfig;
use unfold_core::OptionChain;
use unfold_core::OptionKind::Call;
use unfold_core::OptionKind::Put;
use unfold_core::PremiumStyle;
use unfold_core::PremiumStyle::FuturesStyle;
use unfold_core::PremiumStyle::Upfront;
use unfold_core::Quote;
use unfold_core::unfold;
use unfold_core::unfold_with;

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

const GRID: [f64; 7] = [0.9, 0.95, 0.975, 1.0, 1.025, 1.05, 1.1];

const CASES: [(&str, Option<PremiumStyle>); 7] = [
    ("ext_crash_250iv", None),
    ("syn_american_discrete_div", None),
    ("ext_limit_up_fut", None),
    ("syn_futures_style_margin", None),
    ("syn_crypto_inverse_pure", None),
    ("ext_limit_up_fut", Some(Upfront)),
    ("syn_futures_style_margin", Some(FuturesStyle)),
];

fn fixture(name: &str, american_futures: Option<PremiumStyle>) -> TestResult<OptionChain> {
    #[derive(Deserialize)]
    struct Fixture {
        input: OptionChain,
    }
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("../fixtures/{name}.json"));
    let mut chain = serde_json::from_slice::<Fixture>(&fs::read(path)?)?.input;
    assert!(
        chain.expiries.len() >= 3,
        "{name} needs at least three expiries"
    );
    if let Some(style) = american_futures {
        chain.spec = ContractSpec::linear_futures(American, style);
    }
    if name == "ext_limit_up_fut" {
        let quotes = &mut chain.expiries[0].quotes;
        let mid = quotes.len() / 2;
        assert!(quotes[mid].has_bid_and_ask());
        quotes[mid].tick = Some(2.0 * chain.tick);
    }
    // Anchor one inverse expiry and leave the others to parity.
    if chain.spec.is_inverse() {
        chain.expiries[0].public_forward = Some(50_120.0);
    }
    Ok(chain)
}

fn scaled(mut chain: OptionChain, factor: f64) -> OptionChain {
    // Inverse premiums and ticks are denominated in coin.
    let premium = if chain.spec.is_inverse() { 1.0 } else { factor };
    chain.tick *= premium;
    chain.spot_ref = chain.spot_ref.map(|s| s * factor);
    for e in &mut chain.expiries {
        e.public_forward = e.public_forward.map(|f| f * factor);
        for q in &mut e.quotes {
            q.strike *= factor;
            q.bid = q.bid.map(|p| p * premium);
            q.ask = q.ask.map(|p| p * premium);
            q.tick = q.tick.map(|tick| tick * premium);
        }
    }
    chain
}

fn shuffle<T: PartialEq + Clone>(items: &mut [T]) {
    assert!(items.len() >= 3);
    let original = items.to_vec();
    // Stride by three to split call/put pairs and mix strikes within each wing.
    let order = [0, 2, 1]
        .into_iter()
        .flat_map(|start| (start..original.len()).step_by(3));
    for (item, i) in items.iter_mut().zip(order) {
        item.clone_from(&original[i]);
    }
    assert!(items != original, "shuffle preserved input order");
    assert!(
        !items.iter().eq(original.iter().rev()),
        "shuffle only reversed input"
    );
}

#[test]
fn changing_price_units_preserves_the_fit() -> TestResult {
    for (name, american_futures) in CASES {
        let chain = fixture(name, american_futures)?;
        let base = unfold(&chain)?;
        for factor in [10.0, 0.01] {
            // The American early stopping threshold is also in price units.
            let mut config = FitConfig::default();
            config.american.premium_tolerance *= factor;
            let changed = unfold_with(&scaled(chain.clone(), factor), &config)?;
            compare_fit(
                &base,
                &changed,
                chain.expiries.len(),
                Comparison::Scale(factor),
            )?;
        }
    }
    Ok(())
}

#[test]
fn permuting_expiries_and_quotes_preserves_the_fit() -> TestResult {
    for (name, american_futures) in CASES {
        let mut chain = fixture(name, american_futures)?;
        let base = unfold(&chain)?;
        shuffle(&mut chain.expiries);
        for e in &mut chain.expiries {
            shuffle(&mut e.quotes);
            let strikes = e.quotes.iter().map(|q| q.strike);
            assert!(
                !strikes.clone().is_sorted() && !strikes.rev().is_sorted(),
                "{name} still has monotone strikes at {}",
                e.maturity
            );
        }
        compare_fit(
            &base,
            &unfold(&chain)?,
            chain.expiries.len(),
            Comparison::Permute,
        )?;
    }
    Ok(())
}

#[derive(Clone, Copy)]
enum Comparison {
    Scale(f64),
    Permute,
    Regroup,
}

impl Comparison {
    fn factor(self) -> f64 {
        match self {
            Self::Scale(factor) => factor,
            Self::Permute | Self::Regroup => 1.0,
        }
    }

    #[track_caller]
    fn close(self, left: f64, right: f64) {
        let tol = match self {
            Self::Permute => 1e-10,
            Self::Scale(_) | Self::Regroup => 1e-7,
        };
        assert_relative_eq!(left, right, epsilon = tol, max_relative = tol);
    }
}

fn compare_fit(base: &Fit, changed: &Fit, n: usize, check: Comparison) -> TestResult {
    let spec = base.surface.spec();
    let factor = check.factor();
    for fit in [base, changed] {
        assert!(
            fit.audit.as_ref().ok_or("missing audit")?.passed,
            "audit failed for {spec:?}"
        );
        assert_eq!(fit.surface.expiries().len(), n);
        assert!(fit.surface.expiries().map(|e| e.maturity()).is_sorted());
        let carry = fit.surface.carry();
        assert_eq!(carry.spot().is_some(), !spec.is_futures());
        assert_eq!(
            carry.dividends().is_some(),
            !spec.is_futures() && !spec.is_inverse()
        );
    }
    let calendar = |fit: &Fit| {
        fit.audit
            .as_ref()?
            .calendar
            .as_ref()
            .map(|c| (c.passed, c.checked_pairs, c.skipped_pairs))
    };
    let coverage = calendar(base);
    assert_eq!(
        coverage,
        calendar(changed),
        "calendar audit changed for {spec:?}"
    );
    if n > 1 && !spec.is_futures() {
        assert!(
            coverage.is_some_and(|(_, checked, _)| checked > 0),
            "no calendar pairs checked for {spec:?}"
        );
    }
    let a = base.surface.carry();
    let b = changed.surface.carry();
    if let Some(spot) = a.spot() {
        check.close(spot, b.spot().unwrap() / factor);
    }
    if let Some(schedule) = a.dividends() {
        let events = b.dividends().unwrap().events();
        if spec.is_american() {
            assert!(!events.is_empty());
        }
        assert_eq!(schedule.events().len(), events.len());
        for (left, right) in schedule.events().iter().zip(events) {
            assert_eq!(
                (left.earliest, left.latest, left.estimated_time),
                (right.earliest, right.latest, right.estimated_time)
            );
            check.close(left.present_value, right.present_value / factor);
        }
    }
    for (left, right) in base.surface.expiries().zip(changed.surface.expiries()) {
        compare_curve(left, right, spec, check)?;
    }
    let a = base.diagnostics.quote_fit;
    let b = changed.diagnostics.quote_fit;
    let premium = if spec.is_inverse() { 1.0 } else { factor };
    assert_eq!(a.n_evaluated_quotes, b.n_evaluated_quotes);
    if !matches!(check, Comparison::Scale(_)) {
        assert_eq!(a.inside_spread_pct, b.inside_spread_pct);
        assert_eq!(a.within_one_tick_pct, b.within_one_tick_pct);
    }
    check.close(a.mean_outside_ticks, b.mean_outside_ticks);
    check.close(a.max_outside_ticks, b.max_outside_ticks);
    check.close(a.max_outside_price, b.max_outside_price / premium);
    Ok(())
}

fn compare_curve(
    a: Expiry<'_>,
    b: Expiry<'_>,
    spec: ContractSpec,
    check: Comparison,
) -> TestResult {
    let factor = check.factor();
    assert_eq!(a.maturity(), b.maturity());
    assert_eq!(a.delivery(), b.delivery());
    assert_eq!(a.label(), b.label());
    check.close(a.forward(), b.forward() / factor);
    let discounted = !spec.is_inverse() && !spec.is_futures_style_margin();
    assert_eq!(a.discount_factor().is_some(), discounted);
    assert_eq!(b.discount_factor().is_some(), discounted);
    if let Some(d) = a.discount_factor() {
        check.close(d, b.discount_factor().unwrap());
    }
    let premium = if spec.is_inverse() { 1.0 } else { factor };
    let mut ivs = Vec::new();
    for x in GRID {
        let k = x * a.forward();
        let scaled = factor * k;
        let left = a.distribution().normalized().density(x);
        let right = b.distribution().normalized().density(x);
        // A second derivative amplifies solver noise when the problem size changes.
        match check {
            Comparison::Regroup => {
                assert_relative_eq!(left, right, epsilon = 1e-6, max_relative = 1e-6)
            }
            _ => check.close(left, right),
        }
        for kind in [Call, Put] {
            check.close(
                a.pricer().normalized().european_price(kind, x)?,
                b.pricer().normalized().european_price(kind, x)?,
            );
            check.close(
                a.european_price(kind, k)?,
                b.european_price(kind, scaled)? / premium,
            );
            if spec.is_american() {
                check.close(a.price(kind, k)?, b.price(kind, scaled)? / premium);
            }
        }
        match (a.iv(k)?, b.iv(scaled)?) {
            (Some(left), Some(right)) => {
                check.close(left, right);
                ivs.push(x);
            }
            (None, None) => {}
            pair => panic!("IV availability changed at K={k}: {pair:?}"),
        }
    }
    assert!(
        ivs.iter().any(|&x| x < 1.0) && ivs.contains(&1.0) && ivs.iter().any(|&x| x > 1.0),
        "expected IVs on both wings and at ATM at maturity {}, got {ivs:?}",
        a.maturity()
    );
    if matches!(check, Comparison::Regroup) {
        assert_eq!(
            ivs.len(),
            GRID.len(),
            "incomplete IV grid for {:?}",
            a.label()
        );
    }
    Ok(())
}

const DELIVERY_TICK: f64 = 5e-6;

fn futures_expiry(
    style: PremiumStyle,
    delivery: &str,
    t: f64,
    forward: f64,
    vol: f64,
) -> ExpiryQuotes {
    // The upfront discount curve is shared and smoothed across maturities.
    // Parity midpoints on a straight line keep its slope unchanged when interleaved.
    let discount = if style == Upfront {
        1.0 - 0.02 * t
    } else {
        1.0
    };
    let half_spread = match delivery {
        "A" => 0.5 * DELIVERY_TICK,
        "B" => DELIVERY_TICK,
        _ => panic!("unknown delivery {delivery}"),
    };
    let mut e = ExpiryQuotes::new(t, Vec::new());
    e.delivery = Some(delivery.into());
    e.label = Some(format!("{delivery}-{t}"));
    e.public_forward = Some(forward);
    for x in GRID {
        let k = x * forward;
        let call = discount * forward * reference_call(x, vol * vol * t);
        let put = call + discount * (k - forward);
        assert!(
            call.min(put) > half_spread,
            "nonpositive bid for {delivery} at K={k}"
        );
        e.quotes
            .push(Quote::call(k, call - half_spread, call + half_spread));
        e.quotes
            .push(Quote::put(k, put - half_spread, put + half_spread));
    }
    e
}

#[test]
fn interleaved_deliveries_match_separate_fits() -> TestResult {
    for style in [Upfront, FuturesStyle] {
        let spec = ContractSpec::linear_futures(European, style);
        let input = OptionChain::new(
            spec,
            DELIVERY_TICK,
            vec![
                futures_expiry(style, "A", 0.25, 100.0, 0.32),
                futures_expiry(style, "B", 0.35, 120.0, 0.16),
                futures_expiry(style, "A", 0.55, 100.0, 0.32),
                futures_expiry(style, "B", 0.70, 120.0, 0.16),
            ],
        );
        let joint = unfold(&input)?;
        let audit = joint.audit.ok_or("missing audit")?;
        assert!(audit.passed, "joint audit failed for {style:?}");
        let calendar = audit.calendar.ok_or("missing calendar")?;
        assert_eq!((calendar.checked_pairs, calendar.skipped_pairs), (2, 3));
        assert_eq!(calendar.passed, Some(true));
        assert_eq!(joint.surface.expiries().len(), 4);
        for id in ["A", "B"] {
            let mut single = input.clone();
            single
                .expiries
                .retain(|e| e.delivery.as_deref() == Some(id));
            let separate = unfold(&single)?;
            assert!(
                separate.audit.ok_or("missing audit")?.passed,
                "audit failed for {style:?} delivery {id}"
            );
            assert_eq!(separate.surface.expiries().len(), 2);
            for e in separate.surface.expiries() {
                let label = e.label().ok_or("missing label")?;
                compare_curve(
                    e,
                    joint
                        .surface
                        .expiry_by_label(label)
                        .ok_or("missing joint expiry")?,
                    spec,
                    Comparison::Regroup,
                )?;
            }
        }
    }
    Ok(())
}
