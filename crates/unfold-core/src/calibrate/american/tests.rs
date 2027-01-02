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

mod spot;

use super::*;
use crate::ExerciseStyle::American;
use crate::ExpiryQuotes;
use crate::OptionChain;
use crate::OptionKind;
use crate::PremiumStyle::Upfront;
use crate::Quote;
use crate::engine::FitConfig;
use crate::engine::Pipeline;
use crate::parity::CarryConfig;
use crate::parity::ParitySolver;
use crate::pricing::black::black_price;
use crate::query::expiry::listed_expiry;
use crate::support::testing::american_spot;
use crate::support::testing::binomial_futures_expiry;
use crate::support::testing::paired_expiry;
use crate::support::testing::quoted;

impl Default for AmericanFitConfig {
    fn default() -> Self {
        Pipeline::new(&FitConfig::default()).american_config()
    }
}

impl AmericanFitConfig {
    pub(super) fn carry_config(&self) -> CarryConfig {
        CarryConfig {
            allow_negative_rates: self.allow_negative_rates,
            max_rate: self.max_rate,
        }
    }
}

#[test]
fn only_a_damping_limited_step_releases_a_binding_floor() {
    let mut trust = Trust::new(false);
    trust.accepted_step(AcceptedStep::Limited { stationary: false });
    assert_eq!(trust.floor, Trust::NORMAL_FLOOR);
    trust.damping = trust.floor;
    trust.accepted_step(AcceptedStep::Unconstrained);
    assert_eq!(trust.damping, Trust::NORMAL_FLOOR);
    trust.accepted_step(AcceptedStep::Limited { stationary: false });
    assert!(trust.floor < Trust::NORMAL_FLOOR);
    assert_eq!(trust.damping, trust.floor);

    // A stability floor can be below the initial numerical floor.
    let low = trust.damping;
    trust.rejected = 2;
    trust.accepted_step(AcceptedStep::Limited { stationary: true });
    assert_eq!(trust.damping, low);
    trust.dampen();
    trust.floor = trust.damping;
    let stable = trust.damping;
    trust.accepted_step(AcceptedStep::Limited { stationary: true });
    assert_eq!(trust.damping, stable);
    trust.accepted_step(AcceptedStep::Limited { stationary: false });
    assert!(trust.damping < stable, "{}", trust.damping);
    trust.dampen();
    trust.accepted_step(AcceptedStep::Unconstrained);
    assert!(
        trust.damping < 30. * stable && trust.damping >= stable,
        "{}",
        trust.damping
    );
}

fn fit_book(
    chain: &PreparedChain<'_>,
    cfg: &AmericanFitConfig,
) -> Result<(Carry, Candidate, TerminalPrices)> {
    let screened =
        ParitySolver::new(&cfg.carry_config()).screen_american(chain, cfg.quote_selection)?;
    let selection = vec![ResolvedQuoteSelection::OtmOnly; chain.expiries.len()];
    let solved = AmericanSolver::new(cfg).fit(
        chain,
        &screened.working,
        Pipeline::new(&FitConfig::default()).american_seed(&screened),
        &selection,
        None,
        CashPolicy::Joint,
    )?;
    Ok((
        screened.carry,
        Candidate::from_fit(solved.surface, cfg.american.min_tree_steps),
        solved.cache,
    ))
}

fn otm() -> AmericanFitConfig {
    AmericanFitConfig {
        quote_selection: crate::QuoteSelection::OtmOnly,
        ..Default::default()
    }
}

#[test]
fn single_and_interleaved_delivery_fits() -> Result<()> {
    let spec = ContractSpec::linear_futures(American, Upfront);
    let expiry = |t, delivery: &str, f, d| {
        let wing = (delivery == "A").then_some(80.);
        let strikes = wing.into_iter().chain([f - 10., f, f + 10.]);
        let mut e = paired_expiry(t, strikes, |kind, k| {
            let v = black_price(kind, f, k, t, 0.3, d);
            if kind == OptionKind::Put && Some(k) == wing {
                Quote::ask_only(kind, k, v + 0.01)
            } else {
                quoted(kind, k, v - 0.01, v + 0.01)
            }
        });
        if delivery == "B" {
            // Screening removes this impossible bid, but it was listed as a spread.
            e.quotes.push(Quote::call(145., 30., 30.02));
        }
        e.delivery = Some(delivery.into());
        e
    };
    let expiries = vec![
        expiry(0.75, "A", 100., 0.97),
        expiry(0.5, "B", 125., 1.),
        expiry(0.25, "A", 100., 0.99),
    ];
    let single = OptionChain::new(spec, 0.01, vec![expiries[0].clone()]);
    let chain = single.prepare()?;
    // Even a loose tolerance cannot let the first feasible step certify itself.
    let mut cfg = otm();
    cfg.american.tolerance_ticks = 100.;
    let (_, surface, _) = fit_book(&chain, &cfg)?;
    cfg.american.max_iterations = 1;
    assert!(fit_book(&chain, &cfg).is_err_and(|e| e.kind() == SolverFailure));
    let range = listed_expiry(surface.queries(), 0)
        .unwrap()
        .quoted_strike_range();
    assert_eq!(range, Some((90., 110.)));
    let input = OptionChain::new(spec, 0.01, expiries);
    let chain = input.prepare()?;
    let (raw, surface, cache) = fit_book(&chain, &otm())?;
    assert!(raw.d[0] < raw.d[1]);
    let carry = surface.carry();
    assert!(carry.d.windows(2).all(|w| w[0] >= w[1]));
    for (j, (f, hi)) in [(100., 110.), (125., 145.), (100., 110.)]
        .into_iter()
        .enumerate()
    {
        assert!((carry.f[j] - f).abs() < 0.01);
        let expiry = listed_expiry(surface.queries(), j).unwrap();
        assert_eq!(expiry.quoted_strike_range(), Some((f - 10., hi)));
        let pricer = expiry.pricer();
        for r in &chain.rows[chain.expiries[j].rows.clone()] {
            cache.assert_scoring_price(
                surface.pricing(),
                j,
                r.kind,
                r.strike,
                pricer.price(r.kind, r.strike)?,
            );
        }
    }
    Ok(())
}

#[test]
fn same_side_bids_cannot_unlock_a_published_discount() -> Result<()> {
    let spec = ContractSpec::linear_futures(American, Upfront);
    let discount = |call| -> Result<_> {
        let quotes = vec![
            Quote::call(101., 4.4, 4.6),
            call,
            Quote::bid_only(OptionKind::Put, 110., 11.),
        ];
        let mut e = ExpiryQuotes::new(0.5, quotes);
        e.public_forward = Some(100.);
        let input = OptionChain::new(spec, 0.01, vec![e]);
        let (raw, surface, _) = fit_book(&input.prepare()?, &otm())?;
        Ok((raw.d[0], surface.carry().d[0]))
    };
    let (seed, fitted) = discount(Quote::bid_only(OptionKind::Call, 110., 1.2))?;
    assert_eq!(fitted, seed);
    let (seed, fitted) = discount(Quote::call(110., 1.2, 1.21))?;
    let parity = (11. - 1.21) / (110. - 100.);
    assert!((fitted - parity).abs() < (seed - parity).abs());
    Ok(())
}

#[test]
fn multi_delivery_rate_curve_pass2_exact_inverted_and_extreme() -> Result<()> {
    let spec = ContractSpec::linear_futures(American, Upfront);
    let solve = |rate,
                 paired: [usize; 3],
                 unpaired: &[usize],
                 curve: &[(f64, f64)],
                 publish: bool|
     -> Result<Carry> {
        let expiry = |level, steps, half| {
            binomial_futures_expiry(
                level,
                rate,
                0.20,
                steps,
                1. / 800.,
                (-8..=8).map(|i| level + 2. * f64::from(i)),
                (half, 1e-4),
            )
        };
        let mut expiries = vec![];
        for ((id, level), steps) in [("A", 100.), ("B", 105.), ("C", 110.)]
            .into_iter()
            .zip(paired)
        {
            let mut e = expiry(level, steps, 0.01);
            e.delivery = Some(id.into());
            e.public_forward = publish.then_some(level);
            expiries.push(e);
        }
        for &steps in unpaired {
            let mut e = expiry(115., steps, 0.05);
            e.delivery = Some("U".into());
            e.quotes.retain(|q| q.kind == OptionKind::Call);
            e.public_forward = Some(115.);
            expiries.push(e);
        }
        let mut input = OptionChain::new(spec, 0.01, expiries);
        input.rate_curve = curve
            .iter()
            .map(|&(t, r)| crate::RatePoint::new(t, r))
            .collect();
        Ok(fit_book(&input.prepare()?, &otm())?.1.carry().clone())
    };

    // A zero shift still pins the unpaired expiry to the supplied curve.
    let paired = [400, 500, 600];
    let exact = solve(0.05, paired, &[800], &[(0.5, 0.05), (1., 0.05)], false)?;
    assert!(
        (exact.zero_rates().unwrap()[3] - 0.05).abs() < 1e-3,
        "{exact:?}"
    );

    // Propagate the inverted target immediately within the unpaired delivery.
    let inverted = solve(
        0.01,
        paired,
        &[800, 1200],
        &[(0.5, 0.055), (1., 0.055), (1.5, 0.036)],
        false,
    )?;
    let d = inverted.discount_factors().unwrap();
    assert!(d.windows(2).all(|w| w[0] >= w[1] - 1e-12), "{d:?}");
    assert!(d[3] < d[2] - 1e-3 && (d[4] - d[3]).abs() < 1e-9, "{d:?}");

    // Clamp the extreme curve before shifting.
    let extreme = solve(
        0.02,
        [400, 600, 800],
        &[1000],
        &[(0.5, 0.50), (1.25, 0.50)],
        true,
    )?;
    assert!(
        (extreme.zero_rates().unwrap()[3] - 0.02).abs() < 0.005,
        "{extreme:?}"
    );
    Ok(())
}

#[test]
fn sparse_one_sided_american_futures_sqp_converges_under_strong_smoothing() -> Result<()> {
    // A sparse, wide-spread upfront American futures expiry with only a one-sided
    // put bid alongside OTM calls creates strong collinearity between the free forward
    // and the heavily regularized right wing (Gauss-Newton under-stepping).
    let spec = ContractSpec::linear_futures(American, Upfront);
    let strikes = (88..=112).step_by(4).map(f64::from);
    let near = paired_expiry(0.40, strikes, |kind, k| {
        let price = black_price(kind, 94., k, 0.40, 0.20, 0.945);
        quoted(kind, k, (price - 0.05).max(0.05), price + 0.05)
    });
    let far = vec![
        Quote::put(96., 2.68, 3.00),
        Quote::put(100., 2.02, 5.00),
        Quote::call(110., 2.70, 13.93),
        Quote::bid_only(OptionKind::Put, 110., 7.85),
        Quote::call(113., 4.18, 5.78),
        Quote::call(117., 3.15, 5.10),
        Quote::call(120., 2.60, 2.80),
    ];
    let chain = OptionChain::new(spec, 0.016, vec![near, ExpiryQuotes::new(0.82, far)]);
    let fit = crate::unfold(&chain)?;
    assert!(fit.audit.expect("audit").passed);
    assert!(
        fit.diagnostics.american_iterations <= 35,
        "expected accelerated SQP convergence well within budget, got {}",
        fit.diagnostics.american_iterations
    );
    Ok(())
}

#[test]
fn fixed_discount_and_heterogeneous_bounds() -> Result<()> {
    for fixed in [0.98, 0.985] {
        let mut bounds = [
            DiscountBounds::from_pair(0.9, 1.),
            DiscountBounds::from_pair(fixed, fixed),
            DiscountBounds::from_pair(0.95, 0.99),
        ];
        propagate_bounds(&mut bounds)?;
        assert_eq!(
            bounds,
            [
                DiscountBounds::from_pair(fixed, 1.),
                DiscountBounds::from_pair(fixed, fixed),
                DiscountBounds::from_pair(0.95, fixed),
            ]
        );
    }
    Ok(())
}

#[test]
fn verification_detects_changes_in_raw_and_published_payments() -> Result<()> {
    let books = [0.25, 0.5]
        .map(|t| ExpiryQuotes::new(t, vec![Quote::call(100., 4., 5.), Quote::put(100., 4., 5.)]));
    let input = american_spot(100., books.into());
    let chain = input.prepare()?;
    let seed = ParitySolver::new(&CarryConfig::default()).estimate(&chain)?;
    let schedule = |pv| {
        trial_carry(
            &seed,
            &chain,
            100.,
            vec![100.; 2],
            vec![0.99, 0.98],
            vec![pv, 1.],
        )
        .unwrap()
        .dividends
        .unwrap()
    };
    let below = schedule(0.0499);
    let above = schedule(0.0501);
    let [raw, effective] = dividend_changes(&above, &below, 1);
    assert!(raw.abs() < 0.001 && effective > 0.05);
    assert!(
        dividend_changes(&schedule(0.0502), &above, 1)
            .iter()
            .all(|v| v.abs() < 0.001)
    );
    assert!(dividend_changes(&below, &schedule(0.04), 0)[0] > 0.001);
    Ok(())
}
