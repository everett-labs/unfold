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

//! Carry queries at listed and interpolated maturities.

use serde::Serialize;

use crate::ir::carry::CarryCurve;
use crate::ir::carry::log_discount_between;
use crate::ir::chain::DeliveryGroup;
use crate::ir::contract::ContractSpec;
use crate::ir::contract::PremiumStyle;
use crate::ir::contract::SettlementKind;
use crate::ir::contract::UnderlyingKind;
use crate::pricing::surface::dividend_ratio;
use crate::pricing::surface::off_midpoint_log_jump;
use crate::pricing::surface::smooth_log_ratio;
use crate::support::error::Result;
use crate::support::error::UnfoldError;
use crate::support::error::positive;

/// Carry at one maturity in years. Optional values follow the columns of [`CarryCurve`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct CarryPoint {
    pub maturity: f64,
    pub forward: f64,
    pub discount_factor: Option<f64>,
    pub prepaid_forward: Option<f64>,
    pub zero_rate: Option<f64>,
    pub implied_yield: Option<f64>,
}

/// Treatment of inferred dividends between listed spot expiries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DividendPolicy {
    /// Spread inferred discrete dividends smoothly across enclosing intervals.
    #[default]
    Smooth,
    /// Apply each inferred dividend at its
    /// [`ImpliedDividend::estimated_time`](crate::ImpliedDividend::estimated_time)
    /// (the declared ex-date when supplied, or the window midpoint otherwise).
    /// The drop is right-continuous and takes effect for `maturity >= estimated_time`.
    DiscreteAtEstimatedTime,
}

/// Options shared by [`CarryCurve::interpolate_with`] and
/// [`Surface::interpolate_expiry_with`](crate::Surface::interpolate_expiry_with).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CarryQuery<'a> {
    /// Exact futures delivery name. Leave unset for spot.
    pub delivery: Option<&'a str>,
    /// Only affects linear spot contracts.
    pub dividends: DividendPolicy,
}

enum CarryStrategy {
    LinearSpot,
    InverseSpot,
    UpfrontFutures,
    FuturesMargin,
}

impl From<ContractSpec> for CarryStrategy {
    fn from(spec: ContractSpec) -> Self {
        use PremiumStyle::*;
        use SettlementKind::*;
        use UnderlyingKind::*;

        match (spec.settlement(), spec.underlying(), spec.premium_style()) {
            (Linear, Spot, Upfront) => Self::LinearSpot,
            (Inverse, _, _) => Self::InverseSpot,
            (Linear, Futures, Upfront) => Self::UpfrontFutures,
            (Linear, _, FuturesStyle) => Self::FuturesMargin,
        }
    }
}

enum CarryTarget {
    Exact(usize),
    Between(CarryInterval),
}

struct CarryInterval {
    first: usize,
    hi: usize,
    listed_discount_and_rate: Option<(f64, f64)>,
    maturity: f64,
    start: f64,
    end: f64,
    midpoint: f64,
    weight: f64,
}

impl CarryInterval {
    fn left(&self, values: &[f64], origin: f64) -> f64 {
        self.hi.checked_sub(1).map_or(origin, |j| values[j])
    }

    fn blend(&self, left: f64, right: f64) -> f64 {
        (1.0 - self.weight) * left + self.weight * right
    }

    fn log_dividend_adjustment(&self, left: f64, right: f64, pv: f64, ex_time: Option<f64>) -> f64 {
        if pv == 0.0 {
            return 0.0;
        }
        match ex_time {
            Some(t) if t != self.midpoint => {
                let event_weight = (t - self.start) / (self.end - self.start);
                let jump = off_midpoint_log_jump(left, right, pv, event_weight);
                let exponent = if self.maturity < t {
                    self.weight
                } else {
                    self.weight - 1.0
                };
                exponent * jump
            }
            _ => {
                let ratio = dividend_ratio(left, right, pv);
                let exponent = if self.maturity < self.midpoint {
                    self.weight
                } else {
                    self.weight - 1.0
                };
                2.0 * exponent * ratio.ln()
            }
        }
    }
}

impl CarryPoint {
    fn forward_only(maturity: f64, forward: f64) -> Self {
        Self {
            maturity,
            forward,
            discount_factor: None,
            prepaid_forward: None,
            zero_rate: None,
            implied_yield: None,
        }
    }
}

impl CarryCurve {
    /// Interpolate with smooth dividends and no explicit delivery.
    pub fn interpolate(&self, maturity: f64) -> Result<CarryPoint> {
        self.interpolate_with(maturity, CarryQuery::default())
    }

    /// Interpolate log-linearly up to the last fitted maturity. Spot curves
    /// extend back to time zero (exclusive) only when a spot price is available.
    /// Futures queries stay within one delivery's listed range. With multiple
    /// deliveries, specify a name unless querying an unnamed expiry exactly.
    /// Pass `curve.maturities()[j]` directly for an exact listed-node match.
    pub fn interpolate_with(&self, maturity: f64, query: CarryQuery<'_>) -> Result<CarryPoint> {
        self.interpolate_in_group(maturity, query)
            .map(|(point, _)| point)
    }

    pub(crate) fn interpolate_in_group(
        &self,
        maturity: f64,
        query: CarryQuery<'_>,
    ) -> Result<(CarryPoint, &DeliveryGroup)> {
        let (target, group) = self.resolve_target(maturity, query.delivery)?;
        let point = match target {
            CarryTarget::Exact(j) => self.point_at(j),
            CarryTarget::Between(interval) => match CarryStrategy::from(self.spec) {
                CarryStrategy::LinearSpot => self.linear_spot(&interval, query.dividends),
                CarryStrategy::InverseSpot => self.inverse_spot(&interval),
                CarryStrategy::UpfrontFutures => self.upfront_futures(&interval),
                CarryStrategy::FuturesMargin => self.futures_margin(&interval),
            },
        };
        if !point.forward.is_finite()
            || ![
                point.discount_factor,
                point.prepaid_forward,
                point.zero_rate,
                point.implied_yield,
            ]
            .into_iter()
            .flatten()
            .all(f64::is_finite)
        {
            exn::bail!(UnfoldError::invalid_input("non-finite carry point"));
        }
        Ok((point, group))
    }

    pub(crate) fn point_at(&self, j: usize) -> CarryPoint {
        CarryPoint {
            maturity: self.times[j],
            forward: self.f[j],
            discount_factor: self.discount_factors().map(|d| d[j]),
            prepaid_forward: self.prepaid_forwards().map(|a| a[j]),
            zero_rate: self.zero_rates().map(|r| r[j]),
            implied_yield: self.implied_yields().map(|q| q[j]),
        }
    }

    fn linear_spot(&self, interval: &CarryInterval, dividends: DividendPolicy) -> CarryPoint {
        let log_d = self.log_discount(interval);
        let log_a = self.log_prepaid_ratio(interval, dividends);
        CarryPoint {
            maturity: interval.maturity,
            // Rounding a subnormal discount before division can overflow the forward.
            forward: (self.s0.ln() + log_a - log_d).exp(),
            discount_factor: Some(log_d.exp()),
            prepaid_forward: Some((self.s0.ln() + log_a).exp()),
            zero_rate: Some(-log_d / interval.maturity),
            implied_yield: Some(-log_a / interval.maturity),
        }
    }

    fn inverse_spot(&self, interval: &CarryInterval) -> CarryPoint {
        let left = interval.left(&self.f, self.s0);
        let forward = interval.blend(left.ln(), self.f[interval.hi].ln()).exp();
        CarryPoint::forward_only(interval.maturity, forward)
    }

    fn upfront_futures(&self, interval: &CarryInterval) -> CarryPoint {
        let forward = self.f[interval.first];
        let (discount, rate) = self.discount_and_rate(interval);
        CarryPoint {
            maturity: interval.maturity,
            forward,
            discount_factor: Some(discount),
            prepaid_forward: Some(discount * forward),
            zero_rate: Some(rate),
            implied_yield: None,
        }
    }

    fn futures_margin(&self, interval: &CarryInterval) -> CarryPoint {
        CarryPoint::forward_only(interval.maturity, self.f[interval.first])
    }

    fn discount_and_rate(&self, interval: &CarryInterval) -> (f64, f64) {
        interval.listed_discount_and_rate.unwrap_or_else(|| {
            let log_d = self.log_discount(interval);
            (log_d.exp(), -log_d / interval.maturity)
        })
    }

    fn log_discount(&self, interval: &CarryInterval) -> f64 {
        let left = interval.left(&self.d, 1.0);
        log_discount_between(left, self.d[interval.hi], interval.weight)
    }

    fn log_prepaid_ratio(&self, interval: &CarryInterval, dividends: DividendPolicy) -> f64 {
        let left = interval.left(&self.a, self.s0);
        let right = self.a[interval.hi];
        let smooth = smooth_log_ratio(left, right, self.s0, interval.weight);
        match dividends {
            DividendPolicy::Smooth => smooth,
            DividendPolicy::DiscreteAtEstimatedTime => {
                let (pv, ex_time) = self.dividends.as_ref().map_or((0.0, None), |s| {
                    (s.pv_steps[interval.hi], s.ex_times[interval.hi])
                });
                smooth + interval.log_dividend_adjustment(left, right, pv, ex_time)
            }
        }
    }

    fn resolve_target(
        &self,
        maturity: f64,
        delivery: Option<&str>,
    ) -> Result<(CarryTarget, &DeliveryGroup)> {
        positive("maturity", maturity)?;
        let hi = self.times.partition_point(|&t| t < maturity);
        let &end = self
            .times
            .get(hi)
            .ok_or_else(|| UnfoldError::invalid_input("maturity exceeds the last expiry"))?;
        let listed = (end == maturity).then_some(hi);
        let group = self.query_group(delivery, listed)?;
        let first = group.first_expiry();
        let earliest = self.spot().map_or(self.times[first], |_| 0.0);
        let (_, &last) = group.slice(&self.times).last();
        if !(earliest..=last).contains(&maturity) {
            exn::bail!(UnfoldError::invalid_input(format!(
                "maturity outside fitted range for {}",
                group.display_name()
            )));
        }
        if let Some(j) = listed.filter(|&j| self.calendar.group_of(j).id() == group.id()) {
            return Ok((CarryTarget::Exact(j), group));
        }

        let start = hi.checked_sub(1).map_or(0.0, |j| self.times[j]);
        let interval = CarryInterval {
            first,
            hi,
            listed_discount_and_rate: listed.map(|j| (self.d[j], self.r[j])),
            maturity,
            start,
            end,
            midpoint: start.midpoint(end),
            weight: (maturity - start) / (end - start),
        };
        Ok((CarryTarget::Between(interval), group))
    }

    fn query_group(&self, delivery: Option<&str>, listed: Option<usize>) -> Result<&DeliveryGroup> {
        let groups = self.calendar.groups();
        match (delivery, groups) {
            (Some(_), _) if !self.spec.is_futures() => {
                exn::bail!(UnfoldError::invalid_input(
                    "spot contracts have no delivery"
                ))
            }
            (Some(name), _) => Ok(groups
                .iter()
                .find(|g| self.deliveries()[g.first_expiry()].as_deref() == Some(name))
                .ok_or_else(|| UnfoldError::invalid_input(format!("unknown delivery {name:?}")))?),
            (None, [only]) => Ok(only),
            // Unnamed futures each form a singleton with no selectable name.
            (None, _) => Ok(listed
                .filter(|&j| self.deliveries()[j].is_none())
                .map(|j| self.calendar.group_of(j))
                .ok_or_else(|| {
                    UnfoldError::invalid_input("multiple futures deliveries, specify delivery")
                })?),
        }
    }
}

#[cfg(test)]
mod tests {
    use approx::assert_abs_diff_eq;

    use super::*;
    use crate::support::numerics::monotone_lerp;

    #[test]
    fn off_midpoint_log_jump_matches_midpoint_formula_and_exact_pv_step() {
        // At these weights the smooth prepaid is 1e150 in either direction,
        // even though dividing the PV by the smaller endpoint overflows.
        for (left, right, a) in [(1e-200, 1e200, 0.875), (1e200, 1e-200, 0.125)] {
            let z = off_midpoint_log_jump(left, right, 1e150, a);
            assert_abs_diff_eq!((a * z).exp() - ((a - 1.) * z).exp(), 1., epsilon = 1e-12);
        }

        for (left, right, pv) in [
            (100.0, 98.5, 1.5),
            (100.0, 96.0, 0.001),
            (100.0, 50.0, 40.0),
            (100.0, 102.0, 2.0),
        ] {
            let closed = 2.0 * dividend_ratio(left, right, pv).ln();
            let solved = off_midpoint_log_jump(left, right, pv, 0.5);
            assert_abs_diff_eq!(solved, closed, epsilon = 1e-13 * (1.0 + closed));
        }

        for a in [1e-25, 1e-12, 1e-8, 0.05, 0.12, 0.88, 0.99, 1.0 - 1e-8] {
            for (left, right, pv) in [
                (100.0, 98.0, 1e-6),
                (100.0, 97.5, 2.0),
                (100.0, 60.0, 35.0),
                (100.0, 100.0, 95.0),
            ] {
                let z = off_midpoint_log_jump(left, right, pv, a);
                assert!(z.is_finite() && z > 0.0, "a={a}, pv={pv}, z={z}");
                let smooth = monotone_lerp(left.ln(), right.ln(), a);
                let before = (smooth + a * z).exp();
                let after = (smooth + (a - 1.0) * z).exp();
                assert_abs_diff_eq!(before - after, pv, epsilon = 1e-11 * (left + pv));
                if a > 1e-3 && a < 1.0 - 1e-3 {
                    let slope_before = (before.ln() - left.ln()) / a;
                    let slope_after = (right.ln() - after.ln()) / (1.0 - a);
                    assert_abs_diff_eq!(slope_before, slope_after, epsilon = 1e-11);
                }
            }
        }
    }
}
