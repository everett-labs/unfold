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

//! Infer forwards F, discounts D and prepaid forwards A = D F from put-call parity.
//! Linear spot contracts also identify a spot level and discrete dividends.

mod inverse;
mod joint;
mod pairs;
mod qp;
pub(crate) mod screen;
mod sparse;

use crate::ir::carry::CarryCurve;
use crate::ir::carry::CarrySource;
use crate::ir::carry::ForwardCurve;
use crate::ir::chain::PreparedChain;
use crate::ir::contract::ContractSpec;
use crate::parity::inverse::estimate;
use crate::parity::joint::fit;
use crate::parity::pairs::ForwardReference;
use crate::parity::pairs::ParityData;
use crate::parity::pairs::collect_with;
use crate::parity::screen::ExercisePlateau;
use crate::prepare::priors::Publication;
use crate::prepare::priors::discount_bounds;
use crate::prepare::priors::linear_curve;
use crate::prepare::priors::rate_bounds;
use crate::prepare::priors::rate_floor;
use crate::support::error::Result;
use crate::support::error::UnfoldError;
use crate::support::error::positive;

/// Bounds on fitted zero rates for linear contracts with upfront premiums.
/// American futures enforce these bounds across deliveries in maturity order.
#[derive(Debug, Clone)]
pub struct CarryConfig {
    /// Allow rates down to −5% and discount factors that rise with maturity.
    /// Defaults to `false`, which requires nonnegative rates.
    pub allow_negative_rates: bool,
    /// Annualized, continuously compounded rate cap. Defaults to `0.15` (15%).
    /// For futures with a published forward, the fit uses the lower of this cap and 6%.
    pub max_rate: f64,
}

impl Default for CarryConfig {
    fn default() -> Self {
        Self {
            allow_negative_rates: false,
            max_rate: 0.15,
        }
    }
}

impl CarryConfig {
    /// Check that [`Self::max_rate`] is finite and strictly positive.
    pub fn validate(&self) -> Result<()> {
        positive("carry.max_rate", self.max_rate)
    }

    /// Legal annualized zero-rate interval `(min_rate, max_rate)` for this contract.
    pub(crate) fn rate_bounds(&self, spec: ContractSpec, published: bool) -> (f64, f64) {
        rate_bounds(
            rate_floor(self.allow_negative_rates),
            self.max_rate,
            spec,
            published,
        )
    }

    /// Use one discount interval for the raw quote screen and both carry programs.
    pub(crate) fn discount_bounds(
        &self,
        spec: ContractSpec,
        t: f64,
        published: bool,
    ) -> (f64, f64) {
        discount_bounds(self.rate_bounds(spec, published), t)
    }
}

/// Reference discount for the published forward screen and the futures QP prior.
fn futures_discount_prior(spec: ContractSpec, t: f64) -> f64 {
    if spec.is_futures_style_margin() {
        1.0
    } else {
        (-0.02 * t).exp()
    }
}

fn extract_plateaus(data: &ParityData) -> Vec<ExercisePlateau> {
    data.exercise_windows
        .iter()
        .map(|e| {
            let discount = (e.spot - e.call.mid.value()) / e.call.strike;
            ExercisePlateau {
                expiry: e.expiry,
                discount,
                dividend_pv: e.put.mid.value() + e.spot - discount * e.put.strike,
            }
        })
        .collect()
}

/// Estimate carry from raw quotes, seeding the direct fit for American contracts.
pub(crate) fn estimate_carry(chain: &PreparedChain<'_>, cfg: &CarryConfig) -> Result<CarryCurve> {
    estimate_carry_with(chain, cfg, false).map(|(curve, _)| curve)
}

/// Seed each American futures delivery independently. The direct fit
/// enforces the shared discount bounds after quote selection.
pub(crate) fn direct_seed(
    chain: &PreparedChain<'_>,
    cfg: &CarryConfig,
    paired_only: bool,
    previous: Option<(&CarryCurve, &[usize])>,
) -> Result<CarryCurve> {
    direct_seed_with_plateaus(chain, cfg, paired_only, previous).map(|(curve, _)| curve)
}

pub(super) fn direct_seed_with_plateaus(
    chain: &PreparedChain<'_>,
    cfg: &CarryConfig,
    paired_only: bool,
    previous: Option<(&CarryCurve, &[usize])>,
) -> Result<(CarryCurve, Vec<ExercisePlateau>)> {
    let groups = chain.calendar.groups();
    if groups.len() == 1 {
        return estimate_carry_with(chain, cfg, paired_only);
    }

    let mut slots = vec![None; chain.expiries.len()];
    for group in groups {
        let indices = group.expiries();
        // OTM rescreening invalidates only deliveries that lost pairs.
        if let Some((prior, _)) = previous
            .filter(|(_, counts)| indices.iter().all(|&j| chain.pairs[j].len() == counts[j]))
        {
            for &j in indices {
                slots[j] = Some((prior.f[j], prior.d[j], prior.a[j], prior.sources()[j]));
            }
            continue;
        }
        let seed = estimate_carry(&chain.delivery_block(group), cfg)?;
        for (i, &j) in indices.iter().enumerate() {
            slots[j] = Some((seed.f[i], seed.d[i], seed.a[i], seed.sources()[i]));
        }
    }
    let mut forwards = Vec::with_capacity(slots.len());
    let mut discounts = Vec::with_capacity(slots.len());
    let mut prepaid = Vec::with_capacity(slots.len());
    let mut sources = Vec::with_capacity(slots.len());
    for slot in slots {
        let Some((f, d, a, source)) = slot else {
            exn::bail!(UnfoldError::solver_failure("missing delivery carry"));
        };
        forwards.push(f);
        discounts.push(d);
        prepaid.push(a);
        sources.push(source);
    }
    let initial = forwards[0];
    let deliveries = chain
        .expiries
        .iter()
        .map(|e| e.delivery.map(str::to_owned))
        .collect();
    let curve = ForwardCurve {
        spec: chain.spec,
        calendar: chain.calendar.clone(),
        expiries: chain
            .expiries
            .iter()
            .map(|e| e.label.map(str::to_owned))
            .collect(),
        times: chain.expiries.iter().map(|e| e.maturity).collect(),
        forwards,
        sources,
    }
    .linear(deliveries, discounts, prepaid, initial, None);
    Ok((curve, Vec::new()))
}

pub(crate) fn plateaus(
    chain: &PreparedChain<'_>,
    cfg: &CarryConfig,
    paired_only: bool,
) -> Result<Vec<ExercisePlateau>> {
    Ok(extract_plateaus(&collect_with(chain, cfg, paired_only)?))
}

fn estimate_carry_with(
    chain: &PreparedChain<'_>,
    cfg: &CarryConfig,
    paired_only: bool,
) -> Result<(CarryCurve, Vec<ExercisePlateau>)> {
    let expiries: Vec<_> = chain
        .expiries
        .iter()
        .map(|e| e.label.map(str::to_owned))
        .collect();
    let times: Vec<_> = chain.expiries.iter().map(|e| e.maturity).collect();
    let spec = chain.spec;
    if spec.is_inverse() {
        return Ok((estimate(chain, expiries, times)?, Vec::new()));
    }

    let data = collect_with(chain, cfg, paired_only)?;
    let plateaus = extract_plateaus(&data);
    let mut estimates = fit(&data, &times, chain, cfg)?;
    let sources = data
        .slices
        .iter()
        .map(|slice| match slice.reference {
            ForwardReference::SpotFallback(_) => CarrySource::SpotReference,
            _ => CarrySource::JointFit {
                parity_pairs: slice.pairs.iter().filter(|p| p.reliability > 0.0).count(),
                public_forward_weight: slice.published.map(|anchor| anchor.weight),
            },
        })
        .collect();
    let mut forwards: Vec<_> = estimates
        .prepaid
        .iter()
        .zip(&estimates.discounts)
        .map(|(a, d)| a / d)
        .collect();
    if spec.is_futures() {
        for group in chain.calendar.groups() {
            let first = group.first_expiry();
            let (f, sync) = match data.slices[first].reference {
                ForwardReference::SpotFallback(price) => (price, group.expiries()),
                _ => (forwards[first], group.tail_expiries()),
            };
            for &j in sync {
                forwards[j] = f;
                estimates.prepaid[j] = estimates.discounts[j] * f;
            }
        }
    }
    let curve = linear_curve(
        chain,
        times,
        expiries,
        estimates,
        forwards,
        sources,
        Publication::Threshold,
    )?;
    Ok((curve, plateaus))
}

#[cfg(test)]
mod tests {
    use approx::assert_abs_diff_eq;

    use super::*;
    use crate::CarryQuery;
    use crate::DividendPolicy;
    use crate::ExerciseStyle::American;
    use crate::ExpiryQuotes;
    use crate::OptionChain;
    use crate::PremiumStyle::Upfront;
    use crate::Quote;

    #[test]
    fn direct_seed_refreshes_the_whole_delivery_that_lost_a_pair() -> Result<()> {
        let spec = ContractSpec::linear_futures(American, Upfront);
        let cfg = CarryConfig::default();
        let mut books = [
            (0.1, "A", 100.),
            (0.2, "B", 150.),
            (0.3, "A", 100.),
            (0.4, "B", 150.),
        ]
        .map(|(t, delivery, k)| {
            let quotes = vec![Quote::call(k, 4.9, 5.1), Quote::put(k, 4.9, 5.1)];
            let mut expiry = ExpiryQuotes::new(t, quotes);
            expiry.delivery = Some(delivery.into());
            expiry
        });
        books[2]
            .quotes
            .extend([Quote::call(101., 4.79, 4.81), Quote::put(101., 5.19, 5.21)]);
        let check = |seed: &CarryCurve, books: &[ExpiryQuotes]| -> Result<()> {
            for indices in [[0, 2], [1, 3]] {
                let input = OptionChain::new(spec, 0.01, indices.map(|j| books[j].clone()).into());
                let reference = estimate_carry(&input.prepare()?, &cfg)?;
                for (i, j) in indices.into_iter().enumerate() {
                    assert_eq!(seed.point_at(j), reference.point_at(i));
                    assert_eq!(seed.sources()[j], reference.sources()[i]);
                }
            }
            Ok(())
        };
        let input = OptionChain::new(spec, 0.01, books.to_vec());
        let chain = input.prepare()?;
        let prior = direct_seed(&chain, &cfg, false, None)?;
        check(&prior, &books)?;

        let counts = chain.pairs.iter().map(Vec::len).collect::<Vec<_>>();
        books[2].quotes.pop();
        let screened = OptionChain::new(spec, 0.01, books.to_vec());
        let next = direct_seed(&screened.prepare()?, &cfg, false, Some((&prior, &counts)))?;
        check(&next, &books)?;
        assert!(prior.forwards()[0] - next.forwards()[0] > 0.01);
        for j in [1, 3] {
            assert_eq!(next.point_at(j), prior.point_at(j));
        }
        Ok(())
    }

    #[test]
    fn exercise_plateau_implies_consistent_trial_carry() -> crate::Result<()> {
        let books = [(0.25, -0.5), (0.5, 0.), (0.75, 0.)].map(|(t, extra)| {
            let mut quotes = vec![Quote::call(100., 4., 5.), Quote::put(100., 4., 5.)];
            for (k, mid) in [(80., 20.8 + extra), (90., 10.9 + extra)] {
                quotes.push(Quote::call(k, mid - 0.01, mid + 0.01));
                quotes.push(Quote::put(200. - k, mid - 0.01, mid + 0.01));
            }
            ExpiryQuotes::new(t, quotes)
        });
        let mut input = OptionChain::new(ContractSpec::linear_spot(American), 0.01, books.into());
        input.spot_ref = Some(100.);
        let chain = input.prepare()?;
        let cfg = Default::default();
        let [plateau]: [_; 1] = plateaus(&chain, &cfg, false)?.try_into().unwrap();
        assert_eq!(plateau.expiry, 1);
        assert_abs_diff_eq!(plateau.discount, 0.99, epsilon = 1e-12);
        assert_abs_diff_eq!(plateau.dividend_pv, 2., epsilon = 1e-12);
        for (t, prepaid, dividend) in [(0.5, 0.01_f64.exp(), 0.15), (1., 0.02_f64.exp(), 0.25)] {
            let (prepaid_cap, dividend_cap) = CarryCurve::caps(t);
            assert_abs_diff_eq!(prepaid_cap, prepaid, epsilon = 1e-12);
            assert_abs_diff_eq!(dividend_cap, dividend, epsilon = 1e-12);
        }
        let carry = estimate_carry(&chain, &cfg)?;
        let d = plateau.discount;
        let pv = plateau.dividend_pv;
        let forwards = vec![100., 98. / d, 98. / d];
        let trial = carry.trial(&chain, 100., forwards, vec![1., d, d], vec![0., pv, 0.])?;
        assert_abs_diff_eq!(trial.prepaid_forwards().unwrap()[1], 98., epsilon = 1e-12);
        let cash = trial.dividends().unwrap()[0].estimated_cash;
        assert_abs_diff_eq!(cash, 2. / d.sqrt(), epsilon = 1e-12);
        Ok(())
    }

    #[test]
    fn american_carry_preserves_yields_and_scales_tree_prices_exactly() -> crate::Result<()> {
        let books = [0.25, 0.75].map(|t| {
            ExpiryQuotes::new(t, vec![Quote::call(100., 4., 5.), Quote::put(100., 4., 5.)])
        });
        let mut input = OptionChain::new(ContractSpec::linear_spot(American), 0.01, books.into());
        input.spot_ref = Some(100.);
        input.declared_dividends = vec![crate::DeclaredDividend::date_only(0.4)];
        let chain = input.prepare()?;
        let seed = estimate_carry(&chain, &CarryConfig::default())?;
        let trial = |scale| {
            seed.trial(
                &chain,
                100. * scale,
                vec![99. * scale, 96. * scale],
                vec![1., 1.],
                vec![0., 2. * scale],
            )
        };
        let base = trial(1.)?;
        let times = [0., 0.25, 0.75];
        let tree = base.tree_schedule(&times);
        for scale in [1. / 128., 1024.] {
            let scaled = trial(scale)?;
            let scaled_tree = scaled.tree_schedule(&times);
            for t in [0., 0.1, 0.25, 0.4, 0.75] {
                assert_eq!(
                    scaled_tree.prepaid_with_dividends(t),
                    scale * tree.prepaid_with_dividends(t),
                    "scale={scale}, t={t}"
                );
            }
            assert_eq!(
                scaled.implied_yields().unwrap(),
                base.implied_yields().unwrap()
            );
            assert_eq!(scaled.tree_dividends(1).0, base.tree_dividends(1).0);
            for dividends in [
                DividendPolicy::Smooth,
                DividendPolicy::DiscreteAtEstimatedTime,
            ] {
                let query = CarryQuery {
                    delivery: None,
                    dividends,
                };
                assert_eq!(
                    scaled.interpolate_with(0.4, query)?.implied_yield.unwrap(),
                    base.interpolate_with(0.4, query)?.implied_yield.unwrap(),
                    "scale={scale}, dividends={dividends:?}"
                );
            }
        }

        // The final prepaid is finite even though its ratio to spot overflows.
        let extreme = seed.trial(&chain, 0.25, vec![0.25, 1e308], vec![1.; 2], vec![0.; 2])?;
        let tree = extreme.tree_schedule(&times);
        for (t, expected) in [(0.25, 0.25), (0.5, 5e153), (0.75, 1e308)] {
            approx::assert_relative_eq!(
                tree.prepaid_with_dividends(t),
                expected,
                max_relative = 1e-12
            );
        }

        for spot in [2., 2_f64.powi(-30)] {
            let flat = seed.trial(
                &chain,
                spot,
                vec![f64::MAX / 2.; 2],
                vec![2.; 2],
                vec![0.; 2],
            )?;
            let midpoint = flat.tree_schedule(&times).prepaid_with_dividends(0.5);
            assert!(midpoint.is_finite(), "spot={spot}, midpoint={midpoint}");
            approx::assert_relative_eq!(midpoint, f64::MAX, max_relative = 1e-12);
        }
        Ok(())
    }
}
