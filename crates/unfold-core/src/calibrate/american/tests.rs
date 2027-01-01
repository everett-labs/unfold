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

pub(super) mod spot;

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
        let mut quotes = vec![];
        let wing = (delivery == "A").then_some(80.);
        for k in wing.into_iter().chain([f - 10., f, f + 10.]) {
            let price = |kind| black_price(kind, f, k, t, 0.3, d);
            let (c, p) = (price(OptionKind::Call), price(OptionKind::Put));
            quotes.push(Quote::call(k, c - 0.01, c + 0.01));
            quotes.push(if Some(k) == wing {
                Quote::ask_only(OptionKind::Put, k, p + 0.01)
            } else {
                Quote::put(k, p - 0.01, p + 0.01)
            });
        }
        if delivery == "B" {
            // Screening removes this impossible bid, but it was listed as a spread.
            quotes.push(Quote::call(145., 30., 30.02));
        }
        let mut e = ExpiryQuotes::new(t, quotes);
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
    let binomial_expiry = |delivery: &str, level: f64, rate: f64, steps: usize, half: f64| {
        const DT: f64 = 1. / 800.;
        let up = (0.20 * DT.sqrt()).exp();
        let p = 1. / (1. + up);
        let disc = (-rate * DT).exp();
        let mut quotes = Vec::new();
        for k in (-8..=8).map(|i| level + 2. * f64::from(i)) {
            for (kind, sign) in [(OptionKind::Call, 1.), (OptionKind::Put, -1.)] {
                let mut values = vec![0.; steps + 2];
                for n in (0..=steps).rev() {
                    let mut f = level * up.powi(-(n as i32));
                    for i in 0..=n {
                        let hold = disc * ((1. - p) * values[i] + p * values[i + 1]);
                        values[i] = hold.max(sign * (f - k));
                        f *= up * up;
                    }
                }
                let mid = values[0];
                quotes.push(if mid > half + 1e-4 {
                    if kind == OptionKind::Call {
                        Quote::call(k, mid - half, mid + half)
                    } else {
                        Quote::put(k, mid - half, mid + half)
                    }
                } else {
                    Quote::ask_only(kind, k, (mid + half).max(0.01))
                });
            }
        }
        let mut e = ExpiryQuotes::new(steps as f64 * DT, quotes);
        e.delivery = Some(delivery.into());
        e
    };
    let unpaired_calls = |delivery: &str, level: f64, rate: f64, steps: usize| {
        let mut e = binomial_expiry(delivery, level, rate, steps, 0.05);
        e.quotes.retain(|q| q.kind == OptionKind::Call);
        e.public_forward = Some(level);
        e
    };

    // 1. Pass 2 Some(0.0): exact 5% curve where Pass 1 American trees agree (chain_shift = 0.0);
    //    unpaired delivery pins to the 5% curve rather than European-biased probe.carry.d.
    {
        let mut input = OptionChain::new(
            spec,
            0.01,
            vec![
                binomial_expiry("A", 100., 0.05, 400, 0.01),
                binomial_expiry("B", 105., 0.05, 500, 0.01),
                binomial_expiry("C", 110., 0.05, 600, 0.01),
                unpaired_calls("U", 115., 0.05, 800),
            ],
        );
        input.rate_curve = vec![
            crate::RatePoint::new(0.5, 0.05),
            crate::RatePoint::new(1.0, 0.05),
        ];
        let (_, surface, _) = fit_book(&input.prepare()?, &otm())?;
        let r_unpaired = surface.carry().zero_rates().unwrap()[3];
        assert!(
            (r_unpaired - 0.05).abs() < 1e-3,
            "Pass 2 Some(0.0) should pin unpaired expiry to 5% curve, got {r_unpaired}"
        );
    }

    // 2. Inverted curve + shift across two unpaired expiries in one delivery: immediate propagation
    //    inside block() prevents lo > hi infeasibility.
    {
        let mut input = OptionChain::new(
            spec,
            0.01,
            vec![
                binomial_expiry("A", 100., 0.01, 400, 0.01),
                binomial_expiry("B", 105., 0.01, 500, 0.01),
                binomial_expiry("C", 110., 0.01, 600, 0.01),
                unpaired_calls("U", 115., 0.01, 800),
                unpaired_calls("U", 115., 0.01, 1200),
            ],
        );
        input.rate_curve = vec![
            crate::RatePoint::new(0.5, 0.055),
            crate::RatePoint::new(1.0, 0.055),
            crate::RatePoint::new(1.5, 0.036),
        ];
        let (_, surface, _) = fit_book(&input.prepare()?, &otm())?;
        let d = surface.carry().discount_factors().unwrap();
        assert!(d.windows(2).all(|w| w[0] >= w[1] - 1e-12), "d={d:?}");
        assert!(
            d[3] < d[2] - 1e-3 && (d[4] - d[3]).abs() < 1e-9,
            "inverted second unpaired target must clamp to d[3] < d[2]: d={d:?}"
        );
    }

    // 3. Extreme +50% curve: shifted_curve_rate clamps before shifting so the unpaired delivery
    //    tracks ~2% instead of staying pinned at 6%.
    {
        let published_tight = |delivery: &str, level: f64, steps: usize| {
            let mut e = binomial_expiry(delivery, level, 0.02, steps, 0.01);
            e.public_forward = Some(level);
            e
        };
        let mut input = OptionChain::new(
            spec,
            0.01,
            vec![
                published_tight("A", 100., 400),
                published_tight("B", 105., 600),
                published_tight("C", 110., 800),
                unpaired_calls("U", 115., 0.02, 1000),
            ],
        );
        input.rate_curve = vec![
            crate::RatePoint::new(0.5, 0.50),
            crate::RatePoint::new(1.25, 0.50),
        ];
        let (_, surface, _) = fit_book(&input.prepare()?, &otm())?;
        let r_unpaired = surface.carry().zero_rates().unwrap()[3];
        assert!(
            (r_unpaired - 0.02).abs() < 0.005,
            "extreme +50% curve should shift clamped cap to ~2%, got {r_unpaired}"
        );
    }

    Ok(())
}

#[test]
fn sparse_one_sided_american_futures_sqp_converges_under_strong_smoothing() -> Result<()> {
    // A sparse, wide-spread upfront American futures expiry with only a one-sided
    // put bid alongside OTM calls creates strong collinearity between the free forward
    // and the heavily regularized right wing (Gauss-Newton under-stepping).
    let spec = ContractSpec::linear_futures(American, Upfront);
    let mut near = Vec::new();
    for k in [88., 92., 96., 100., 104., 108., 112.] {
        let c = black_price(OptionKind::Call, 94., k, 0.40, 0.20, 0.945);
        let p = black_price(OptionKind::Put, 94., k, 0.40, 0.20, 0.945);
        near.push(Quote::call(k, (c - 0.05).max(0.05), c + 0.05));
        near.push(Quote::put(k, (p - 0.05).max(0.05), p + 0.05));
    }
    let far = vec![
        Quote::put(96., 2.68, 3.00),
        Quote::put(100., 2.02, 5.00),
        Quote::call(110., 2.70, 13.93),
        Quote::bid_only(OptionKind::Put, 110., 7.85),
        Quote::call(113., 4.18, 5.78),
        Quote::call(117., 3.15, 5.10),
        Quote::call(120., 2.60, 2.80),
    ];
    let chain = OptionChain::new(
        spec,
        0.016,
        vec![ExpiryQuotes::new(0.40, near), ExpiryQuotes::new(0.82, far)],
    );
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
fn fixed_discount_and_heterogeneous_bounds() {
    for fixed in [0.98, 0.985] {
        let mut bounds = [(0.9, 1.), (fixed, fixed), (0.95, 0.99)];
        propagate_bounds(&mut bounds);
        assert_eq!(bounds, [(fixed, 1.), (fixed, fixed), (0.95, fixed)]);
    }
}

#[test]
fn verification_detects_changes_in_raw_and_published_payments() -> Result<()> {
    let books = [0.25, 0.5]
        .map(|t| ExpiryQuotes::new(t, vec![Quote::call(100., 4., 5.), Quote::put(100., 4., 5.)]));
    let mut input = OptionChain::new(ContractSpec::linear_spot(American), 0.01, books.into());
    input.spot_ref = Some(100.);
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
