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

//! Validate external rates and dividends and build linear carry from fitted inputs.

use crate::ir::carry::CarryCurve;
use crate::ir::carry::CarrySource;
use crate::ir::carry::DividendSchedule;
use crate::ir::carry::ForwardCurve;
use crate::ir::carry::MIN_PUBLISHED_DIVIDEND_RATIO;
use crate::ir::chain::PreparedChain;
use crate::ir::chain::PreparedDividend;
use crate::ir::chain::PreparedRateCurve;
use crate::ir::chain::RateNode;
use crate::ir::contract::ContractSpec;
use crate::ir::input::DeclaredDividend;
use crate::ir::input::ExpiryQuotes;
use crate::ir::input::MIN_DIVIDEND_EX_TIME;
use crate::ir::input::RatePoint;
use crate::ir::input::same_maturity;
use crate::support::error::Result;
use crate::support::error::UnfoldError;

impl PreparedRateCurve {
    pub(crate) fn new(spec: ContractSpec, points: &[RatePoint]) -> Result<Option<Self>> {
        if points.is_empty() {
            return Ok(None);
        }
        if spec.is_futures_style_margin() || spec.is_inverse() {
            exn::bail!(UnfoldError::invalid_input(
                "rate_curve requires an upfront linear contract"
            ));
        }
        let mut sorted = Vec::with_capacity(points.len());
        for (i, point) in points.iter().enumerate() {
            if !positive(point.maturity) || !point.zero_rate.is_finite() {
                exn::bail!(UnfoldError::invalid_input(format!(
                    "rate_curve[{i}]: maturity must be finite and positive and zero_rate must be finite"
                )));
            }
            let log_discount = -point.zero_rate * point.maturity;
            if !log_discount.is_finite() || !positive(log_discount.exp()) {
                exn::bail!(UnfoldError::invalid_input(format!(
                    "rate_curve[{i}]: implied discount factor must be finite and positive"
                )));
            }
            sorted.push((
                i,
                RateNode {
                    maturity: point.maturity,
                    zero_rate: point.zero_rate,
                    log_discount,
                },
            ));
        }
        sorted.sort_by(|(_, a), (_, b)| a.maturity.total_cmp(&b.maturity));
        for pair in sorted.windows(2) {
            let (i, a) = pair[0];
            let (j, b) = pair[1];
            if same_maturity(a.maturity, b.maturity) {
                exn::bail!(UnfoldError::invalid_input(format!(
                    "rate_curve[{i}] and rate_curve[{j}] have indistinguishable maturities"
                )));
            }
        }
        Ok(Some(Self::from_nodes(
            sorted.into_iter().map(|(_, node)| node).collect(),
        )))
    }
}

pub(crate) fn prepare_declared_dividends(
    spec: ContractSpec,
    sorted: &[(usize, &ExpiryQuotes)],
    dividends: &[DeclaredDividend],
) -> Result<Vec<Option<PreparedDividend>>> {
    if dividends.is_empty() {
        return Ok(vec![None; sorted.len()]);
    }
    let mut slots: Vec<Option<(usize, PreparedDividend)>> = vec![None; sorted.len()];
    if !(spec.is_american() && !spec.is_futures() && !spec.is_inverse()) {
        exn::bail!(UnfoldError::invalid_input(
            "declared_dividends requires a linear American spot contract"
        ));
    }
    let Some((_, last)) = sorted.last() else {
        exn::bail!(UnfoldError::invalid_input("chain has no expiries"));
    };
    let last_t = last.maturity;
    for (i, div) in dividends.iter().enumerate() {
        if !div.ex_time.is_finite() || div.ex_time <= MIN_DIVIDEND_EX_TIME {
            exn::bail!(UnfoldError::invalid_input(format!(
                "declared_dividends[{i}]: ex_time must be finite and greater than {MIN_DIVIDEND_EX_TIME:e}"
            )));
        }
        if div.amount.is_some_and(|v| !positive(v)) {
            exn::bail!(UnfoldError::invalid_input(format!(
                "declared_dividends[{i}]: amount must be finite and positive"
            )));
        }
        if div.ex_time > last_t || same_maturity(div.ex_time, last_t) {
            exn::bail!(UnfoldError::invalid_input(format!(
                "declared_dividends[{i}]: ex_time must be strictly before the last expiry"
            )));
        }
        let j = sorted.partition_point(|(_, e)| e.maturity < div.ex_time);
        let end = sorted[j].1.maturity;
        let start = j.checked_sub(1).map_or(0.0, |k| sorted[k].1.maturity);
        if same_maturity(div.ex_time, end) || (j > 0 && same_maturity(div.ex_time, start)) {
            exn::bail!(UnfoldError::invalid_input(format!(
                "declared_dividends[{i}]: ex_time is indistinguishable from a listed expiry"
            )));
        }
        let weight = (div.ex_time - start) / (end - start);
        if !(weight > 0.0 && weight < 1.0) {
            exn::bail!(UnfoldError::invalid_input(format!(
                "declared_dividends[{i}]: ex_time is indistinguishable from an expiry window boundary"
            )));
        }
        if let Some((prev_i, _)) = slots[j] {
            exn::bail!(UnfoldError::invalid_input(format!(
                "declared_dividends[{prev_i}] and declared_dividends[{i}] fall in the same expiry window"
            )));
        }
        slots[j] = Some((
            i,
            PreparedDividend {
                ex_time: div.ex_time,
                weight,
                amount: div.amount,
            },
        ));
    }
    Ok(slots.into_iter().map(|s| s.map(|(_, d)| d)).collect())
}

pub(crate) fn rate_floor(allow_negative_rates: bool) -> f64 {
    if allow_negative_rates { -0.05 } else { 0.0 }
}

/// Legal annualized zero-rate interval for the contract and forward source.
pub(crate) fn rate_bounds(
    min_rate: f64,
    max_rate: f64,
    spec: ContractSpec,
    published: bool,
) -> (f64, f64) {
    if spec.is_futures_style_margin() {
        return (0.0, 0.0);
    }
    let max_rate = if spec.is_futures() && published {
        max_rate.min(0.06)
    } else {
        max_rate
    };
    (min_rate, max_rate)
}

/// Discount interval implied by the same zero-rate limits.
pub(crate) fn discount_bounds((min_rate, max_rate): (f64, f64), t: f64) -> (f64, f64) {
    if min_rate == 0.0 && max_rate == 0.0 {
        return (1.0, 1.0);
    }
    let d_lo = (-max_rate * t).exp();
    let d_hi = if min_rate == 0.0 {
        1.0
    } else {
        (-min_rate * t).exp()
    };
    (d_lo, d_hi)
}

pub(crate) fn dividend_cap(t: f64) -> f64 {
    (0.05 + 0.20 * t).min(0.25)
}

pub(crate) fn prepaid_cap(t: f64) -> f64 {
    (0.02 * t).exp()
}

/// Fitted linear carry quantities in contract units, before deriving forwards and yields.
pub(crate) struct LinearCarry {
    pub prepaid: Vec<f64>,
    pub spot: f64,
    pub discounts: Vec<f64>,
    pub dividend_steps: Vec<f64>,
}

pub(crate) enum Publication {
    Threshold,
    Frozen,
}

pub(crate) fn linear_curve(
    chain: &PreparedChain<'_>,
    times: Vec<f64>,
    expiries: Vec<Option<String>>,
    estimates: LinearCarry,
    forwards: Vec<f64>,
    sources: Vec<CarrySource>,
    publication: Publication,
) -> Result<CarryCurve> {
    let spec = chain.spec;
    let LinearCarry {
        prepaid,
        spot,
        discounts,
        dividend_steps: steps,
    } = estimates;
    let ex_times: Vec<Option<f64>> = chain
        .expiries
        .iter()
        .map(|e| e.declared_dividend.map(|d| d.ex_time))
        .collect();
    let dividends = (!spec.is_futures())
        .then(|| match publication {
            Publication::Threshold => {
                DividendSchedule::new(&times, &discounts, steps, ex_times, spot)
            }
            Publication::Frozen => {
                DividendSchedule::from_published(&times, &discounts, steps, ex_times)
            }
        })
        .transpose()?;
    let deliveries = chain
        .expiries
        .iter()
        .map(|e| e.delivery.map(str::to_owned))
        .collect();
    Ok(ForwardCurve {
        spec,
        calendar: chain.calendar.clone(),
        expiries,
        times,
        forwards,
        sources,
    }
    .linear(deliveries, discounts, prepaid, spot, dividends))
}

fn positive(x: f64) -> bool {
    x.is_finite() && x > 0.0
}

impl CarryCurve {
    pub(crate) fn caps(t: f64) -> (f64, f64) {
        (prepaid_cap(t), dividend_cap(t))
    }
}

impl DividendSchedule {
    pub(crate) fn new(
        times: &[f64],
        discounts: &[f64],
        mut pv_steps: Vec<f64>,
        ex_times: Vec<Option<f64>>,
        spot: f64,
    ) -> Result<Self> {
        // Preserve solver coordinates for damping. Apply the reporting
        // threshold only to the schedule used for pricing and yields.
        let raw_steps = pv_steps.clone();
        for step in &mut pv_steps {
            if *step < MIN_PUBLISHED_DIVIDEND_RATIO * spot {
                *step = 0.;
            }
        }
        Self::build(times, discounts, raw_steps, pv_steps, ex_times)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ExerciseStyle;

    #[test]
    fn prepared_rate_curve_interpolates_log_linearly_and_extrapolates_flat() -> Result<()> {
        let spec = ContractSpec::linear_spot(ExerciseStyle::European);
        let points = [
            RatePoint::new(1.0, 0.05),
            RatePoint::from_discount(0.25, (-0.03_f64 * 0.25).exp()),
            RatePoint::new(0.5, 0.04),
        ];
        let curve = PreparedRateCurve::new(spec, &points)?.unwrap();
        // Flat zero-rate extrapolation before the first node and after the last node.
        assert!((curve.zero_rate(0.1) - 0.03).abs() < 1e-14);
        assert!((curve.discount(0.1) - (-0.03_f64 * 0.1).exp()).abs() < 1e-14);
        assert!((curve.zero_rate(2.0) - 0.05).abs() < 1e-14);
        assert!((curve.discount(2.0) - (-0.05_f64 * 2.0).exp()).abs() < 1e-14);
        // Exact node values.
        assert!((curve.zero_rate(0.25) - 0.03).abs() < 1e-14);
        assert!((curve.zero_rate(0.5) - 0.04).abs() < 1e-14);
        assert!((curve.zero_rate(1.0) - 0.05).abs() < 1e-14);
        // Log-linear discount interpolation halfway between 0.5 and 1.0.
        let expected_log_d = 0.5 * (-0.04 * 0.5) + 0.5 * (-0.05 * 1.0);
        assert!((curve.log_discount(0.75) - expected_log_d).abs() < 1e-14);
        assert!((curve.zero_rate(0.75) - (-expected_log_d / 0.75)).abs() < 1e-14);
        assert!((curve.discount(0.75) - expected_log_d.exp()).abs() < 1e-14);
        Ok(())
    }
}
