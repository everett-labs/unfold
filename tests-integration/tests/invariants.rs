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

use approx::assert_relative_eq;
use tests_integration::TestResult;
use tests_integration::load_fixture;
use tests_integration::reference_call;
use tests_integration::spot::spot_book;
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
use unfold_core::score_quotes;
use unfold_core::unfold;
use unfold_core::unfold_with;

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
    let mut chain = load_fixture(name);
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

fn check_price_units(chain: OptionChain) -> TestResult {
    let base = unfold(&chain)?;
    for factor in [10.0, 0.01, 0.7] {
        let changed = unfold(&scaled(chain.clone(), factor))?;
        compare_fit(
            &base,
            &changed,
            chain.expiries.len(),
            Comparison::Scale(factor),
        )?;
    }
    Ok(())
}

#[test]
fn changing_price_units_preserves_the_fit() -> TestResult {
    for (name, american_futures) in CASES {
        check_price_units(fixture(name, american_futures)?)?;
    }
    Ok(())
}

#[test]
fn binary_rescaling_preserves_the_american_fit_exactly() -> unfold_core::Result<()> {
    let chain = load_fixture("syn_american_discrete_div");
    let base = unfold(&chain)?;
    assert_eq!(base.surface.expiries().len(), chain.expiries.len());
    for factor in [1. / 128., 1024.] {
        let changed = unfold(&scaled(chain.clone(), factor))?;
        assert_eq!(changed.surface.expiries().len(), chain.expiries.len());
        for (a, b) in base.surface.expiries().zip(changed.surface.expiries()) {
            assert_eq!(a.forward() * factor, b.forward());
            assert_eq!(a.discount_factor().unwrap(), b.discount_factor().unwrap());
            assert_eq!(
                a.distribution().normalized().prob_above(1.),
                b.distribution().normalized().prob_above(1.)
            );
        }
    }
    Ok(())
}

#[test]
fn american_spot_fit_is_scale_invariant_across_the_first_dividend() -> TestResult {
    check_price_units(spot_book(&[100, 200, 300], &[(150, 1.5)], 0.0))
}

#[test]
fn american_spot_fit_is_scale_invariant_with_tied_strike_neighbors() -> TestResult {
    let mut chain = spot_book(&[100, 200, 300], &[(150, 1.5)], 0.0);
    // Omitting 100 ties 84 and 108 for the fourth neighbor of 96.
    for (i, expiry) in chain.expiries.iter_mut().enumerate() {
        expiry.quotes.retain(|q| match i {
            1 => q.strike % 4.0 == 2.0,
            _ => q.strike % 4.0 == 0.0 && q.strike != 100.0,
        });
    }
    check_price_units(chain)
}

#[test]
fn tied_parity_pairs_preserve_the_american_spot_fit_across_price_units() -> TestResult {
    let mut chain = spot_book(&[200, 320], &[(250, 0.8)], 0.0);
    // Eight pairs have smaller |C - P|. Tie the next two on opposite wings.
    for pair in chain.expiries[0].quotes.chunks_exact_mut(2) {
        let (itm, otm) = match pair[0].strike {
            92.0 => (0, 1),
            110.0 => (1, 0),
            _ => continue,
        };
        pair[itm].bid = pair[otm].bid.map(|p| p + 8.9);
        pair[itm].ask = pair[otm].ask.map(|p| p + 8.9);
    }
    check_price_units(chain)
}

#[test]
fn explicit_quote_ticks_make_the_chain_default_irrelevant() -> TestResult {
    for (name, american_futures) in CASES {
        let mut chain = fixture(name, american_futures)?;
        let tick = chain.tick;
        for expiry in &mut chain.expiries {
            for (i, quote) in expiry.quotes.iter_mut().enumerate() {
                quote.tick = Some(if i % 2 == 0 { tick } else { 2.0 * tick });
            }
        }
        // A fit entirely inside its spreads cannot reveal the wrong tick in the score.
        let book = &mut chain.expiries[0].quotes;
        let mid = book.len() / 2;
        for quote in book[mid..]
            .iter_mut()
            .filter(|q| q.has_bid_and_ask())
            .take(2)
        {
            let bid = quote.ask.unwrap() + 10.0 * tick;
            quote.bid = Some(bid);
            quote.ask = Some(bid + tick);
        }
        let base = unfold(&chain)?;
        assert!(
            base.diagnostics.quote_fit.max_outside_ticks > 0.,
            "{name} needs an outside quote"
        );
        if chain.spec.is_american() {
            assert!(base.diagnostics.american_iterations > 0);
        }
        for factor in [0.1, 10.0] {
            chain.tick = tick * factor;
            let changed = unfold(&chain)?;
            compare_fit(&base, &changed, chain.expiries.len(), Comparison::Exact)?;
            assert_eq!(base.audit, changed.audit);
            assert_eq!(base.diagnostics.quote_fit, changed.diagnostics.quote_fit);
            assert_eq!(
                base.diagnostics.american_iterations,
                changed.diagnostics.american_iterations
            );
            let a = base.surface.carry();
            let b = changed.surface.carry();
            assert_eq!(a.sources(), b.sources());
            assert_eq!(a.prepaid_forwards(), b.prepaid_forwards());
            assert_eq!(a.zero_rates(), b.zero_rates());
            assert_eq!(a.implied_yields(), b.implied_yields());
            assert_eq!(a.dividends(), b.dividends());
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
    Exact,
    Scale(f64),
    Permute,
    Regroup,
}

impl Comparison {
    fn factor(self) -> f64 {
        match self {
            Self::Scale(factor) => factor,
            Self::Exact | Self::Permute | Self::Regroup => 1.0,
        }
    }

    #[track_caller]
    fn close(self, left: f64, right: f64) {
        let tol = match self {
            Self::Exact => return assert_eq!(left, right),
            Self::Permute => 1e-10,
            Self::Regroup => 1e-7,
            Self::Scale(_) => 1e-5,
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
        let events = b.dividends().unwrap();
        if spec.is_american() {
            assert!(!events.is_empty());
        }
        assert_eq!(schedule.len(), events.len());
        for (left, right) in schedule.iter().zip(events) {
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
    if matches!(check, Comparison::Exact | Comparison::Regroup) {
        for p in [0.02, 0.05, 0.50, 0.95, 0.98] {
            check.close(
                a.distribution()
                    .quantile(p)
                    .ok_or("missing base quantile")?,
                b.distribution()
                    .quantile(p)
                    .ok_or("missing refit quantile")?,
            );
        }
    }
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
                check.close(
                    a.early_exercise_premium(kind, k)?,
                    b.early_exercise_premium(kind, scaled)? / premium,
                );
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
const PAIRED_RATIO: f64 = 1.025;

fn american_futures_prices(
    forward: f64,
    strike: f64,
    vol: f64,
    t: f64,
    discount: f64,
) -> (f64, f64) {
    const STEPS: usize = 512;
    let up = (vol * (t / STEPS as f64).sqrt()).exp();
    // Zero futures drift, with reciprocal up/down moves.
    let p = 1. / (1. + up);
    let df = discount.powf(1. / STEPS as f64);
    let payoff = |n: usize, i: usize| forward * up.powi(2 * i as i32 - n as i32) - strike;
    let price = |sign: f64| {
        let mut values: Vec<_> = (0..=STEPS)
            .map(|i| (sign * payoff(STEPS, i)).max(0.))
            .collect();
        for n in (0..STEPS).rev() {
            for i in 0..=n {
                let hold = df * ((1. - p) * values[i] + p * values[i + 1]);
                values[i] = hold.max(sign * payoff(n, i));
            }
        }
        values[0]
    };
    (price(1.), price(-1.))
}

fn futures_expiry(
    rate: f64,
    spec: ContractSpec,
    delivery: &str,
    t: f64,
    forward: f64,
    vol: f64,
    tick: f64,
) -> ExpiryQuotes {
    // The upfront discount curve is shared and smoothed across maturities.
    // Use a straight line through 1 so interleaving preserves the discount slope.
    // At zero rates the American and European futures prices coincide.
    let discount = 1. - rate * t;
    let half_spread = tick / 2.;
    let mut e = ExpiryQuotes::new(t, Vec::new());
    e.delivery = Some(delivery.into());
    e.label = Some(format!("{delivery}-{t}"));
    e.public_forward = Some(forward);
    let early_exercise = spec.is_american() && rate > 0.;
    // Paired strikes anchor the discount without putting a quote exactly on
    // the OTM selection boundary. Scale the wings to span both tail quantiles.
    let strikes: Vec<_> = if early_exercise {
        let wings = (1..=10).flat_map(|i| {
            let up = (vol * f64::from(i) / 5.).exp();
            [1. / up, up]
        });
        [1. / PAIRED_RATIO, PAIRED_RATIO]
            .into_iter()
            .chain(wings)
            .collect()
    } else {
        // At least five strictly OTM puts per delivery for the observed left tail.
        vec![0.8, 0.85, 0.9, 0.95, 0.975, 1., 1.025, 1.05, 1.1, 1.15, 1.2]
    };
    for x in strikes {
        let k = x * forward;
        let (call, put) = if early_exercise {
            american_futures_prices(forward, k, vol, t, discount)
        } else {
            let call = discount * forward * reference_call(x, vol * vol * t);
            (call, call + discount * (k - forward))
        };
        assert!(
            call.min(put) > half_spread,
            "nonpositive bid for {delivery} at K={k}"
        );
        for mut quote in [
            Quote::call(k, call - half_spread, call + half_spread),
            Quote::put(k, put - half_spread, put + half_spread),
        ] {
            let outside_pair = match quote.kind {
                Call => x < 1. / PAIRED_RATIO,
                Put => x > PAIRED_RATIO,
            };
            if early_exercise && outside_pair {
                continue;
            }
            quote.tick = Some(tick);
            e.quotes.push(quote);
        }
    }
    e
}

#[test]
fn widely_separated_futures_prices_preserve_each_delivery() -> TestResult {
    // Futures-style margin settles daily, so the pricing discount is always one.
    for (exercise, style, rate, borrow_forward) in [
        (European, FuturesStyle, 0., false),
        (European, FuturesStyle, 0., true),
        (American, FuturesStyle, 0., false),
        (European, Upfront, 0.05, false),
        (American, Upfront, 0.05, false),
    ] {
        let spec = ContractSpec::linear_futures(exercise, style);
        // Both expiries of each delivery share a single forward.
        let delivery = |id, forward, vol, maturities: [f64; 2]| {
            let tick = DELIVERY_TICK * forward / 100.;
            let books = maturities.map(|t| futures_expiry(rate, spec, id, t, forward, vol, tick));
            OptionChain::new(spec, tick, books.into())
        };
        let mut small = delivery("A", 1., 0.32, [0.25, 0.55]);
        let large = delivery("B", 10_000_000., 0.16, [0.35, 0.70]);
        if borrow_forward {
            // A-0.25 must borrow from A-0.55 despite the nearer B-0.35.
            let first = &mut small.expiries[0];
            first.public_forward = None;
            first.quotes.retain(|quote| quote.kind == Call);
        }
        let mut input = small.clone();
        input.expiries.extend_from_slice(&large.expiries);
        let joint = unfold(&input)?;
        assert!(joint.audit.as_ref().ok_or("missing audit")?.passed);
        assert_eq!(joint.surface.expiries().len(), 4);
        let mut count = 0;
        for single in [small, large] {
            let separate = unfold(&single)?;
            assert!(separate.audit.as_ref().ok_or("missing audit")?.passed);
            assert_eq!(separate.surface.expiries().len(), 2);
            for expiry in separate.surface.expiries() {
                let combined = joint
                    .surface
                    .expiry_by_label(expiry.label().ok_or("missing label")?)
                    .ok_or("missing joint expiry")?;
                compare_curve(expiry, combined, spec, Comparison::Regroup)?;
            }
            let a = separate.diagnostics.quote_fit;
            let b = score_quotes(&joint.surface, &single, 1e-4)?;
            assert!(a.n_evaluated_quotes > 0);
            count += a.n_evaluated_quotes;
            assert_eq!(a.n_evaluated_quotes, b.n_evaluated_quotes);
            assert_eq!(a.inside_spread_pct, b.inside_spread_pct);
            assert_eq!(a.within_one_tick_pct, b.within_one_tick_pct);
            // Compare errors to a hundredth of each delivery's own tick.
            for (left, right) in [
                (a.mean_outside_ticks, b.mean_outside_ticks),
                (a.max_outside_ticks, b.max_outside_ticks),
                (
                    a.max_outside_price / single.tick,
                    b.max_outside_price / single.tick,
                ),
            ] {
                assert_relative_eq!(left, right, epsilon = 0.01);
            }
        }
        assert_eq!(joint.diagnostics.quote_fit.n_evaluated_quotes, count);
    }
    Ok(())
}

#[test]
fn interleaved_deliveries_match_separate_fits() -> TestResult {
    for (exercise, style, rate) in [
        (European, Upfront, 0.02),
        (European, FuturesStyle, 0.),
        (American, Upfront, 0.),
        (American, FuturesStyle, 0.),
        (American, Upfront, 0.05),
    ] {
        let spec = ContractSpec::linear_futures(exercise, style);
        let input = OptionChain::new(
            spec,
            DELIVERY_TICK,
            vec![
                futures_expiry(rate, spec, "A", 0.25, 100.0, 0.32, DELIVERY_TICK),
                futures_expiry(rate, spec, "B", 0.35, 120.0, 0.16, 2. * DELIVERY_TICK),
                futures_expiry(rate, spec, "A", 0.55, 100.0, 0.32, DELIVERY_TICK),
                futures_expiry(rate, spec, "B", 0.70, 120.0, 0.16, 2. * DELIVERY_TICK),
            ],
        );
        // Keep zero inside the admissible interval for the upfront American book.
        let mut config = FitConfig::default();
        config.carry.allow_negative_rates = exercise == American && style == Upfront && rate == 0.;
        let joint = unfold_with(&input, &config)?;
        if spec.is_american() {
            assert!(joint.diagnostics.american_iterations > 0);
        }
        let audit = joint.audit.ok_or("missing audit")?;
        assert!(audit.passed, "joint audit failed for {style:?}");
        let calendar = audit.calendar.ok_or("missing calendar")?;
        assert_eq!((calendar.checked_pairs, calendar.skipped_pairs), (2, 3));
        assert_eq!(calendar.passed, Some(true));
        assert_eq!(joint.surface.expiries().len(), 4);
        let mut premiums = [
            (Call, 1. / PAIRED_RATIO, Vec::new()),
            (Put, PAIRED_RATIO, Vec::new()),
        ];
        for id in ["A", "B"] {
            let mut single = input.clone();
            single
                .expiries
                .retain(|e| e.delivery.as_deref() == Some(id));
            let separate = unfold_with(&single, &config)?;
            if spec.is_american() {
                assert!(separate.diagnostics.american_iterations > 0);
            }
            assert!(
                separate.audit.ok_or("missing audit")?.passed,
                "audit failed for {style:?} delivery {id}"
            );
            assert_eq!(separate.surface.expiries().len(), 2);
            for (e, book) in separate.surface.expiries().zip(&single.expiries) {
                let label = e.label().ok_or("missing label")?;
                let combined = joint
                    .surface
                    .expiry_by_label(label)
                    .ok_or("missing joint expiry")?;
                compare_curve(e, combined, spec, Comparison::Regroup)?;
                if exercise == American && rate > 0. {
                    let forward = book.public_forward.ok_or("missing forward")?;
                    for &mut (kind, ratio, ref mut values) in &mut premiums {
                        let strike = ratio * forward;
                        let premium = e.early_exercise_premium(kind, strike)?;
                        let joint_premium = combined.early_exercise_premium(kind, strike)?;
                        Comparison::Regroup.close(premium, joint_premium);
                        for (expiry, value) in [(e, premium), (combined, joint_premium)] {
                            let price = expiry.price(kind, strike)?;
                            assert_eq!(price - expiry.european_price(kind, strike)?, value);
                        }
                        values.push(premium);
                    }
                }
            }
        }
        if exercise == American && rate > 0. {
            // Leave enough separation to expose a swapped or reused expiry tree.
            for (kind, _, values) in premiums {
                let [a1, a2, b1, b2] = values[..] else {
                    panic!("missing {kind:?} exercise premiums: {values:?}");
                };
                let gap = 1e-3;
                assert!(
                    a1 > gap && b1 > a1 + gap && a2 > b1 + gap && b2 > a2 + gap,
                    "{kind:?} premiums: {values:?}"
                );
            }
        }
    }
    Ok(())
}
