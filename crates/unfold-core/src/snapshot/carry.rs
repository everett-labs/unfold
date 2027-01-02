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

//! Reconstruct and validate carry curves from snapshot rows.

use exn::bail;

use crate::contract::ContractSpec;
use crate::contract::ResolvedQuoteSelection as SnapshotQuoteSelection;
use crate::ir::carry::Carry;
use crate::ir::carry::CarrySource;
use crate::ir::carry::DividendSchedule;
use crate::ir::chain::CalendarEntry;
use crate::ir::chain::DeliveryCalendar;
use crate::ir::chain::PreparedExpiry;
use crate::pricing::american::MIN_DIVIDEND_EX_TIME;
use crate::pricing::carry::ForwardCurve;
use crate::pricing::carry::LinearUnderlying;
use crate::pricing::carry::dividend_ratio;
use crate::pricing::carry::dividend_timing;
use crate::pricing::carry::fill_missing_forwards;
use crate::pricing::carry::off_midpoint_log_jump;
use crate::pricing::carry::published_dividend_schedule;
use crate::pricing::carry::smooth_log_ratio;
use crate::support::error::Result;
use crate::support::error::UnfoldError;
use crate::support::error::non_negative;
use crate::support::error::positive;

/// Borrowed expiry carry fields extracted from a serialized surface snapshot.
#[derive(Debug, Clone, Copy)]
pub(super) struct SnapshotExpiry<'a> {
    pub(super) maturity: f64,
    pub(super) label: Option<&'a str>,
    pub(super) delivery: Option<&'a str>,
    pub(super) quote_selection: SnapshotQuoteSelection,
    pub(super) forward: f64,
    pub(super) prepaid_forward: Option<f64>,
    pub(super) discount_factor: Option<f64>,
    pub(super) dividend_pv_step: Option<f64>,
    pub(super) dividend_ex_time: Option<f64>,
    pub(super) source: CarrySource,
}

pub(super) fn restore_carry(
    spec: ContractSpec,
    spot: Option<f64>,
    rows: &[SnapshotExpiry<'_>],
) -> Result<Carry> {
    if let Some(value) = spot {
        positive("spot", value)?;
    }
    let entries = rows.iter().enumerate().map(|(j, e)| CalendarEntry {
        input_index: j,
        maturity: e.maturity,
        label: e.label,
        delivery: e.delivery,
    });
    let nodes = ForwardCurve {
        spec,
        calendar: DeliveryCalendar::from_entries(spec, entries),
        times: rows.iter().map(|e| e.maturity).collect(),
        expiries: rows.iter().map(|e| e.label.map(str::to_owned)).collect(),
        forwards: rows.iter().map(|e| e.forward).collect(),
        sources: rows.iter().map(|e| e.source).collect(),
    };
    let inputs = CarryInputs { nodes, rows, spot };
    let curve = if spec.is_inverse() {
        inputs.restore_inverse()?
    } else if spec.is_futures() {
        inputs.restore_futures()?
    } else {
        inputs.restore_spot()?
    };
    Ok(curve)
}

fn same_forward(actual: f64, expected: f64) -> bool {
    expected.is_finite() && (actual - expected).abs() <= 1e-9 * expected
}

fn linear_columns(rows: &[SnapshotExpiry<'_>]) -> Result<(Vec<f64>, Vec<f64>)> {
    rows.iter()
        .map(|row| {
            let (Some(d), Some(a)) = (row.discount_factor, row.prepaid_forward) else {
                bail!(UnfoldError::invalid_input("missing linear carry"));
            };
            positive("discount_factor", d)?;
            positive("prepaid_forward", a)?;
            let product = d * row.forward;
            positive("discounted forward", product)?;
            if (product - a).abs() > 1e-9 * a.max(product) {
                bail!(UnfoldError::invalid_input("inconsistent prepaid forward"));
            }
            Ok((d, a))
        })
        .collect()
}

struct CarryInputs<'a> {
    nodes: ForwardCurve,
    rows: &'a [SnapshotExpiry<'a>],
    spot: Option<f64>,
}

impl CarryInputs<'_> {
    fn restore_inverse(self) -> Result<Carry> {
        let Self { nodes, rows, spot } = self;
        // Replay the fit with only direct observations, ignoring all claimed fills.
        let mut sources = nodes.sources.clone();
        let mut expected = nodes.forwards.clone();
        for (f, source) in expected.iter_mut().zip(&sources) {
            if !matches!(
                source,
                CarrySource::PublicForward | CarrySource::InverseParity
            ) {
                *f = f64::NAN;
            }
        }
        fill_missing_forwards(&nodes.times, &mut expected, &mut sources, spot)
            .map_err(|_| UnfoldError::invalid_input("missing inverse anchor"))?;
        for (j, row) in rows.iter().enumerate() {
            if sources[j] != nodes.sources[j]
                || !same_forward(row.forward, expected[j])
                || row.discount_factor.is_some()
                || row.prepaid_forward.is_some()
                || row.dividend_pv_step.is_some()
                || row.dividend_ex_time.is_some()
                || row.quote_selection != SnapshotQuoteSelection::OtmOnly
            {
                bail!(UnfoldError::invalid_input("invalid inverse carry"));
            }
        }
        nodes
            .inverse(spot)
            .map_err(|_| UnfoldError::invalid_input("non-finite carry rates").into())
    }

    fn restore_spot(self) -> Result<Carry> {
        let Self { nodes, rows, spot } = self;
        let spot = spot.ok_or_else(|| UnfoldError::invalid_input("missing spot"))?;
        let (discounts, prepaid) = linear_columns(rows)?;
        let mut steps = Vec::with_capacity(rows.len());
        let mut ex_times = Vec::with_capacity(rows.len());
        for (j, ((row, a), d)) in rows.iter().zip(&prepaid).zip(&discounts).enumerate() {
            // Smooth log forwards are affine between nodes. Discrete carry adds
            // two more extrema candidates at the dividend jump below.
            let log_forward = spot.ln() + (a.ln() - spot.ln()) - d.ln();
            positive("smooth forward", log_forward.exp())?;
            let Some(pv) = row.dividend_pv_step else {
                bail!(UnfoldError::invalid_input("missing dividend step"));
            };
            non_negative("dividend_pv_step", pv)?;
            if let Some(ex_time) = row.dividend_ex_time {
                if !nodes.spec.is_american() {
                    bail!(UnfoldError::invalid_input(
                        "dividend_ex_time requires a linear American spot contract"
                    ));
                }
                let start = j.checked_sub(1).map_or(0.0, |i| nodes.times[i]);
                let end = nodes.times[j];
                let weight = (ex_time - start) / (end - start);
                if pv == 0.0
                    || !ex_time.is_finite()
                    || ex_time <= MIN_DIVIDEND_EX_TIME
                    || ex_time <= start
                    || ex_time >= end
                    || PreparedExpiry::same_maturity(ex_time, start)
                    || PreparedExpiry::same_maturity(ex_time, end)
                    || !(weight > 0.0 && weight < 1.0)
                {
                    bail!(UnfoldError::invalid_input("invalid dividend_ex_time"));
                }
            }
            steps.push(pv);
            ex_times.push(row.dividend_ex_time);
        }
        let dividends = published_dividend_schedule(&nodes.times, &discounts, steps, ex_times)?;
        validate_interpolation(&dividends, &nodes.times, &discounts, &prepaid, spot)?;
        let names = vec![None; rows.len()];
        nodes
            .linear(
                names,
                discounts,
                prepaid,
                LinearUnderlying::Spot { spot, dividends },
            )
            .map_err(|_| UnfoldError::invalid_input("non-finite carry rates").into())
    }

    fn restore_futures(self) -> Result<Carry> {
        let Self { nodes, rows, spot } = self;
        if spot.is_some()
            || rows
                .iter()
                .any(|e| e.dividend_pv_step.is_some() || e.dividend_ex_time.is_some())
        {
            bail!(UnfoldError::invalid_input("unexpected spot or dividend"));
        }
        let (discounts, prepaid) = linear_columns(rows)?;
        let fallback = |j: usize| nodes.sources[j] == CarrySource::SpotReference;
        let mut references = (0..rows.len())
            .filter(|&j| fallback(j))
            .map(|j| nodes.forwards[j]);
        if let Some(common) = references.next() {
            if !references.all(|f| same_forward(f, common)) {
                bail!(UnfoldError::invalid_input(
                    "inconsistent futures spot reference"
                ));
            }
        }
        for group in nodes.calendar.groups() {
            let first = group.first_expiry();
            let last = group.last_expiry();
            let forward = nodes.forwards[first];
            let rest = group.tail_expiries();
            if rest
                .iter()
                .any(|&j| nodes.forwards[j] != forward || fallback(j) != fallback(first))
            {
                bail!(UnfoldError::invalid_input("inconsistent delivery carry"));
            }
            for d in &discounts[first..=last] {
                positive("delivery prepaid forward", d * forward)?;
            }
        }
        // Margin discounts can differ from unity by the solver's feasibility error.
        if nodes.spec.is_futures_style_margin() && discounts.iter().any(|d| (d - 1.).abs() > 1e-6) {
            bail!(UnfoldError::invalid_input("invalid margin discount factor"));
        }
        let deliveries = rows.iter().map(|e| e.delivery.map(str::to_owned)).collect();
        nodes
            .linear(deliveries, discounts, prepaid, LinearUnderlying::Futures)
            .map_err(|_| UnfoldError::invalid_input("non-finite carry rates").into())
    }
}

/// Check the interpolated forward and yield on both sides of each dividend jump.
fn validate_interpolation(
    schedule: &DividendSchedule,
    times: &[f64],
    discounts: &[f64],
    prepaid: &[f64],
    spot: f64,
) -> Result<()> {
    for (j, &pv) in schedule
        .pv_steps
        .iter()
        .enumerate()
        .filter(|&(_, pv)| *pv > 0.)
    {
        let left = j.checked_sub(1).map_or(spot, |i| prepaid[i]);
        let right = prepaid[j];
        let start = j.checked_sub(1).map_or(0.0, |i| times[i]);
        let midpoint = start.midpoint(times[j]);
        let timing = dividend_timing(times, discounts, j, schedule.ex_times[j]);
        // Adjacent floats have no interior query. Listed times use exact nodes.
        if timing.weight == 0. || timing.weight == 1. {
            continue;
        }
        let smooth = smooth_log_ratio(left, right, spot, timing.weight);
        let jump = match schedule.ex_times[j] {
            Some(t) if t != midpoint => off_midpoint_log_jump(left, right, pv, timing.weight),
            _ => {
                let ratio = dividend_ratio(left, right, pv);
                positive("dividend midpoint ratio", ratio)?;
                2.0 * ratio.ln()
            }
        };
        non_negative("dividend log jump", jump)?;
        for exponent in [timing.weight - 1., timing.weight] {
            let log_a = smooth + exponent * jump;
            if !(-log_a / timing.time).is_finite() {
                exn::bail!(UnfoldError::invalid_input("non-finite dividend yield"));
            }
            let a = (spot.ln() + log_a).exp();
            positive("dividend prepaid forward", a)?;
            positive(
                "dividend forward",
                (spot.ln() + log_a - timing.log_discount).exp(),
            )?;
        }
    }
    let mut totals = schedule.published.iter().zip(prepaid);
    if totals.any(|(&pv, a)| pv >= spot || !(a + pv).is_finite()) {
        exn::bail!(UnfoldError::invalid_input("invalid dividend schedule"));
    }
    Ok(())
}

#[cfg(test)]
use crate::support::testing::CarryRow;

#[cfg(test)]
impl Carry {
    pub(crate) fn from_test_rows(
        spec: ContractSpec,
        spot: Option<f64>,
        rows: &[CarryRow],
    ) -> Result<Self> {
        let rows = rows
            .iter()
            .map(|row| SnapshotExpiry {
                maturity: row.maturity,
                label: None,
                delivery: row.delivery,
                quote_selection: SnapshotQuoteSelection::All,
                forward: row.forward,
                prepaid_forward: Some(row.forward * row.discount_factor),
                discount_factor: Some(row.discount_factor),
                dividend_pv_step: row.dividend_pv_step,
                dividend_ex_time: row.dividend_ex_time,
                source: CarrySource::JointFit {
                    parity_pairs: 1,
                    public_forward_weight: None,
                },
            })
            .collect::<Vec<_>>();
        restore_carry(spec, spot, &rows)
    }
}
