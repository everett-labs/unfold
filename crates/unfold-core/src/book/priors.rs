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

//! Validate external rates and declared dividends.

use crate::book::DeclaredDividend;
use crate::book::ExpiryQuotes;
use crate::book::RatePoint;
use crate::contract::ContractSpec;
use crate::ir::chain::PreparedDividend;
use crate::ir::chain::PreparedExpiry;
use crate::ir::chain::PreparedRateCurve;
use crate::ir::chain::RateNode;
use crate::pricing::american::MIN_DIVIDEND_EX_TIME;
use crate::pricing::carry::validate_maturity;
use crate::pricing::carry::validate_rate_time;
use crate::support::error::Result;
use crate::support::error::ResultContextExt;
use crate::support::error::UnfoldError;

pub(super) fn prepare_rates(
    spec: ContractSpec,
    sorted: &[(usize, &ExpiryQuotes)],
    points: &[RatePoint],
) -> Result<Option<PreparedRateCurve>> {
    if points.is_empty() {
        return Ok(None);
    }
    if spec.is_futures_style_margin() || spec.is_inverse() {
        exn::bail!(UnfoldError::invalid_input(
            "rate_curve requires an upfront linear contract"
        ));
    }
    let mut nodes = Vec::with_capacity(points.len());
    for (i, point) in points.iter().enumerate() {
        validate_maturity(&format!("rate_curve[{i}].maturity"), point.maturity)?;
        if !point.zero_rate.is_finite() {
            exn::bail!(UnfoldError::invalid_input(format!(
                "rate_curve[{i}]: zero_rate must be finite"
            )));
        }
        let log_discount = -point.zero_rate * point.maturity;
        validate_rate_time(&format!("rate_curve[{i}]"), log_discount)?;
        nodes.push((
            i,
            RateNode {
                maturity: point.maturity,
                zero_rate: point.zero_rate,
                log_discount,
            },
        ));
    }
    nodes.sort_by(|(_, a), (_, b)| a.maturity.total_cmp(&b.maturity));
    for pair in nodes.windows(2) {
        let (i, a) = pair[0];
        let (j, b) = pair[1];
        if PreparedExpiry::same_maturity(a.maturity, b.maturity) {
            exn::bail!(UnfoldError::invalid_input(format!(
                "rate_curve[{i}] and rate_curve[{j}] have indistinguishable maturities"
            )));
        }
    }
    let curve = PreparedRateCurve::from_nodes(nodes.into_iter().map(|(_, node)| node).collect());
    for &(input_index, expiry) in sorted {
        validate_rate_time(
            &format!("rate_curve at expiries[{input_index}]"),
            curve.log_discount(expiry.maturity),
        )
        .at_expiries([input_index])?;
    }
    Ok(Some(curve))
}

pub(super) fn prepare_declared_dividends(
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
        if div.ex_time > last_t || PreparedExpiry::same_maturity(div.ex_time, last_t) {
            exn::bail!(UnfoldError::invalid_input(format!(
                "declared_dividends[{i}]: ex_time must be strictly before the last expiry"
            )));
        }
        let j = sorted.partition_point(|(_, e)| e.maturity < div.ex_time);
        let end = sorted[j].1.maturity;
        let start = j.checked_sub(1).map_or(0.0, |k| sorted[k].1.maturity);
        if PreparedExpiry::same_maturity(div.ex_time, end)
            || (j > 0 && PreparedExpiry::same_maturity(div.ex_time, start))
        {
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

fn positive(x: f64) -> bool {
    x.is_finite() && x > 0.0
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
        let curve = prepare_rates(spec, &[], &points)?.unwrap();
        // Flat zero-rate extrapolation before the first node and after the last node.
        assert_eq!(curve.zero_rate(0.0), points[1].zero_rate);
        assert_eq!(curve.log_discount(0.0).to_bits(), (-0.0_f64).to_bits());
        assert_eq!(curve.zero_rate(0.1), points[1].zero_rate);
        assert!((curve.discount(0.1) - (-0.03_f64 * 0.1).exp()).abs() < 1e-14);
        assert_eq!(curve.zero_rate(2.0), 0.05);
        assert!((curve.discount(2.0) - (-0.05_f64 * 2.0).exp()).abs() < 1e-14);
        // Exact node values.
        assert!((curve.zero_rate(0.25) - 0.03).abs() < 1e-14);
        assert_eq!(curve.zero_rate(0.5), 0.04);
        assert_eq!(curve.zero_rate(1.0), 0.05);
        // Log-linear discount interpolation halfway between 0.5 and 1.0.
        let expected_log_d: f64 = 0.5 * (-0.04 * 0.5) + 0.5 * (-0.05 * 1.0);
        assert_eq!(curve.log_discount(0.75), expected_log_d);
        assert_eq!(curve.zero_rate(0.75), -expected_log_d / 0.75);
        assert!((curve.discount(0.75) - expected_log_d.exp()).abs() < 1e-14);
        Ok(())
    }
}
