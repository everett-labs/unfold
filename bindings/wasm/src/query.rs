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

//! Queries borrow a fit for the duration of the call. The most recent pricing
//! view for each expiry can reuse the core's lazy American spot schedules.

use self_cell::self_cell;
use serde::Deserialize;
use serde::Serialize;
use unfold_bindings::CarryPoint;
use unfold_bindings::Coordinate;
use unfold_bindings::Failure;
use unfold_bindings::ModelFreeVariance;
use unfold_bindings::OwnedCarryQuery;
use unfold_bindings::Restriction;
use unfold_bindings::evaluate;
use unfold_bindings::strike_bounds;
use unfold_core::DeltaBasis;
use unfold_core::Expiry;
use unfold_core::InterpolatedExpiry;
use unfold_core::OptionKind;
use unfold_core::Pricer;
use unfold_core::Surface;

use crate::encode;
use crate::invalid;

#[derive(Deserialize)]
#[serde(transparent)]
pub(super) struct Query(Operation);

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
enum Operation {
    Pricing(Settings, PriceQuery),
    Iv(f64),
    IvSmoothed(f64),
    TotalVariance(f64),
    Smile(SmileOp),
    ModelFreeVariance,
    ModelFreeVarianceIn(Option<f64>, Option<f64>),
    Distribution(Coordinate, Option<Restriction>, Probability),
    Condition(Coordinate, Option<Restriction>, Option<f64>, Option<f64>),
    Evaluate {
        strikes: Vec<f64>,
        fields: Vec<String>,
        basis: Option<String>,
    },
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) enum InterpolatedOperation {
    Summary,
    EuropeanPrice(OptionKind, f64),
    Iv(f64),
    AtmIv,
    TotalVariance(f64),
    AtmTotalVariance,
    Smile(SmileOp),
    ModelFreeVariance,
    ModelFreeVarianceIn(Option<f64>, Option<f64>),
    Distribution(Coordinate, Option<Restriction>, Probability),
    Condition(Coordinate, Option<Restriction>, Option<f64>, Option<f64>),
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) enum SmileOp {
    SmileAtDelta(OptionKind, f64, Option<String>),
    StrikeForDelta(OptionKind, f64, Option<String>),
    IvAtDelta(OptionKind, f64, Option<String>),
    BlackGreeks(OptionKind, f64, Option<String>),
    SurfaceGreeks(OptionKind, f64, Option<String>),
    DualGreeks(OptionKind, f64),
}

fn basis(name: Option<String>) -> Result<DeltaBasis, Failure> {
    match name {
        None => Ok(DeltaBasis::Forward),
        Some(name) => unfold_bindings::delta_basis(&name).map_err(invalid),
    }
}

// Both views expose the same inherent methods, without a shared core trait.
macro_rules! dispatch_smile {
    ($e:ident, $op:ident) => {
        match $op {
            SmileOp::SmileAtDelta(kind, d, b) => {
                encode($e.smile_at_delta_with(kind, d, basis(b)?)?)
            }
            SmileOp::StrikeForDelta(kind, d, b) => {
                encode($e.strike_for_delta_with(kind, d, basis(b)?)?)
            }
            SmileOp::IvAtDelta(kind, d, b) => encode($e.iv_at_delta_with(kind, d, basis(b)?)?),
            SmileOp::BlackGreeks(kind, k, b) => encode($e.black_greeks_with(kind, k, basis(b)?)?),
            SmileOp::SurfaceGreeks(kind, k, b) => {
                encode($e.surface_greeks_with(kind, k, basis(b)?)?)
            }
            SmileOp::DualGreeks(kind, k) => encode($e.dual_greeks(kind, k)?),
        }
    };
}

#[derive(Serialize)]
struct InterpolatedSummary<'a> {
    delivery: Option<&'a str>,
    carry: CarryPoint,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) enum Probability {
    Mean,
    Moments,
    Mode,
    Densities(Vec<f64>),
    Cdfs(Vec<f64>),
    ProbsAbove(Vec<f64>),
    Quantiles(Vec<f64>),
    Density(f64),
    Cdf(f64),
    ProbAbove(f64),
    ProbBetween(f64, f64),
    QuotedMass,
    Quantile(f64),
}

#[derive(Clone, Copy, Deserialize, PartialEq)]
struct Settings {
    coordinate: Strike,
    min_tree_steps: Option<TreeSteps>,
}

#[derive(Clone, Copy, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
enum Strike {
    Price,
    Normalized,
    LogMoneyness,
}

// JS numbers use f64 on the wire, including integer-valued settings. Check
// before casting so truncation and Rust's saturating float casts cannot apply.
#[derive(Clone, Copy, Deserialize, PartialEq)]
#[serde(try_from = "f64")]
struct TreeSteps(usize);

impl TryFrom<f64> for TreeSteps {
    type Error = &'static str;

    fn try_from(n: f64) -> Result<Self, Self::Error> {
        if n.fract() != 0.0 || !(0.0..=f64::from(u32::MAX)).contains(&n) {
            return Err("min_tree_steps must be a nonnegative 32-bit integer");
        }
        Ok(Self(n as usize))
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
enum PriceQuery {
    Validate,
    Price(OptionKind, f64),
    Prices(Vec<(OptionKind, f64)>),
    EuropeanPrice(OptionKind, f64),
    EarlyExercisePremium(OptionKind, f64),
}

impl Settings {
    fn pricer(self, expiry: Expiry<'_>) -> unfold_core::Result<Pricer<'_>> {
        let mut pricer = expiry.pricer();
        if let Some(TreeSteps(n)) = self.min_tree_steps {
            pricer = pricer.with_min_tree_steps(n)?;
        }
        Ok(match self.coordinate {
            Strike::Price => pricer,
            Strike::Normalized => pricer.normalized(),
            Strike::LogMoneyness => pricer.log_moneyness(),
        })
    }
}

#[derive(PartialEq, Eq)]
struct InterpolatedKey {
    maturity_bits: u64,
    query: OwnedCarryQuery,
}

struct Cache<'a> {
    pricers: Vec<Option<(Settings, Pricer<'a>)>>,
    interpolated: Option<(InterpolatedKey, InterpolatedExpiry<'a>)>,
}

// Keep only the last interpolation per surface so repeated queries share
// the short-end contraction without retaining every maturity a slider visits.
self_cell!(
    pub(super) struct CachedSurface {
        owner: Surface,
        #[not_covariant]
        dependent: Cache,
    }
);

impl From<Surface> for CachedSurface {
    fn from(surface: Surface) -> Self {
        Self::new(surface, |s| Cache {
            pricers: s.expiries().map(|_| None).collect(),
            interpolated: None,
        })
    }
}

impl CachedSurface {
    pub(super) fn query(&mut self, index: usize, Query(op): Query) -> Result<Vec<u8>, Failure> {
        self.with_dependent_mut(|surface, cache| {
            let e = surface
                .expiry(index)
                .ok_or_else(|| invalid("invalid expiry"))?;
            Ok(match op {
                Operation::Pricing(settings, op) => {
                    let slot = &mut cache.pricers[index];
                    let pricer = match slot {
                        Some((active, p)) if *active == settings => p,
                        _ => &mut slot.insert((settings, settings.pricer(e)?)).1,
                    };
                    match op {
                        PriceQuery::Validate => encode(()),
                        PriceQuery::Price(kind, k) => encode(pricer.price(kind, k)?),
                        PriceQuery::Prices(rows) => encode(pricer.prices(&rows)?),
                        PriceQuery::EuropeanPrice(kind, k) => {
                            encode(pricer.european_price(kind, k)?)
                        }
                        PriceQuery::EarlyExercisePremium(kind, k) => {
                            encode(pricer.early_exercise_premium(kind, k)?)
                        }
                    }
                }
                Operation::Iv(k) => encode(e.iv(k)?),
                Operation::Smile(op) => dispatch_smile!(e, op),
                Operation::ModelFreeVariance => {
                    encode(ModelFreeVariance::from(e.model_free_variance()?))
                }
                Operation::ModelFreeVarianceIn(low, high) => {
                    encode(e.model_free_variance_in(strike_bounds(low, high))?)
                }
                Operation::IvSmoothed(k) => encode(e.iv_smoothed(k)?),
                Operation::TotalVariance(k) => encode(e.total_variance(k)?),
                Operation::Evaluate {
                    strikes,
                    fields,
                    basis: b,
                } => encode(evaluate(surface, index, &strikes, &fields, basis(b)?)?),
                Operation::Condition(coordinate, bounds, low, high) => {
                    encode(coordinate.condition(e, bounds, low, high)?)
                }
                Operation::Distribution(coordinate, bounds, op) => {
                    dispatch_distribution(coordinate.distribution(e, bounds)?, op)?
                }
            })
        })
    }

    pub(super) fn query_interpolated(
        &mut self,
        maturity: f64,
        query: OwnedCarryQuery,
        op: InterpolatedOperation,
    ) -> Result<Vec<u8>, Failure> {
        self.with_dependent_mut(|surface, cache| {
            let key = InterpolatedKey {
                maturity_bits: maturity.to_bits(),
                query,
            };
            let slot = &mut cache.interpolated;
            let interp = match slot {
                Some((active, expiry)) if *active == key => expiry,
                _ => {
                    let expiry = surface.interpolate_expiry_with(maturity, key.query.as_query())?;
                    &mut slot.insert((key, expiry)).1
                }
            };
            Ok(match op {
                InterpolatedOperation::Summary => encode(InterpolatedSummary {
                    delivery: interp.delivery(),
                    carry: interp.carry().into(),
                }),
                InterpolatedOperation::EuropeanPrice(kind, k) => {
                    encode(interp.european_price(kind, k)?)
                }
                InterpolatedOperation::Iv(k) => encode(interp.iv(k)?),
                InterpolatedOperation::AtmIv => encode(interp.atm_iv()?),
                InterpolatedOperation::TotalVariance(k) => encode(interp.total_variance(k)?),
                InterpolatedOperation::AtmTotalVariance => encode(interp.atm_total_variance()?),
                InterpolatedOperation::Smile(op) => dispatch_smile!(interp, op),
                InterpolatedOperation::ModelFreeVariance => {
                    encode(ModelFreeVariance::from(interp.model_free_variance()?))
                }
                InterpolatedOperation::ModelFreeVarianceIn(low, high) => {
                    encode(interp.model_free_variance_in(strike_bounds(low, high))?)
                }
                InterpolatedOperation::Distribution(coordinate, bounds, op) => {
                    let d = coordinate.distribution_of(
                        interp.distribution(),
                        interp.forward(),
                        bounds,
                    )?;
                    dispatch_distribution(d, op)?
                }
                InterpolatedOperation::Condition(coordinate, bounds, low, high) => {
                    encode(coordinate.condition_of(
                        interp.distribution(),
                        interp.forward(),
                        bounds,
                        low,
                        high,
                    )?)
                }
            })
        })
    }
}

fn dispatch_distribution(
    d: unfold_core::Distribution<'_>,
    op: Probability,
) -> unfold_core::Result<Vec<u8>> {
    Ok(match op {
        Probability::Mean => encode(d.mean()?),
        Probability::Moments => encode(d.moments()?),
        Probability::Mode => encode(d.mode()?),
        Probability::Densities(v) => encode(d.densities(&v)),
        Probability::Cdfs(v) => encode(d.cdfs(&v)),
        Probability::ProbsAbove(v) => encode(d.probs_above(&v)),
        Probability::Quantiles(v) => encode(d.quantiles(&v)),
        Probability::Density(x) => encode(d.density(x)),
        Probability::Cdf(x) => encode(d.cdf(x)),
        Probability::ProbAbove(x) => encode(d.prob_above(x)),
        Probability::ProbBetween(lo, hi) => encode(d.prob_between(lo, hi)),
        Probability::QuotedMass => encode(d.quoted_mass()),
        Probability::Quantile(p) => encode(d.quantile(p)),
    })
}
