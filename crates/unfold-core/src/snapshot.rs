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

//! Versioned [`SurfaceSnapshot`] wire format and export. Deserialization checks
//! wire syntax and domain types such as [`ContractSpec`] without reconstructing
//! or validating a [`Surface`].

use std::alloc::Layout;
use std::collections::BTreeSet;
use std::result;

use exn::bail;
use serde::Deserialize;
use serde::Serialize;
use serde::Serializer;
use serde::de::Error as DeError;
use serde::ser::Error;

use crate::ir::carry::CarryCurve;
use crate::ir::carry::CarrySource;
use crate::ir::carry::DividendSchedule;
use crate::ir::carry::ForwardCurve;
use crate::ir::carry::dividend_timing;
use crate::ir::chain::DeliveryCalendar;
use crate::ir::contract::ContractSpec;
use crate::ir::contract::ExerciseStyle;
use crate::ir::contract::PremiumStyle;
use crate::ir::contract::ResolvedQuoteSelection as SnapshotQuoteSelection;
use crate::ir::contract::SettlementKind;
use crate::ir::contract::UnderlyingKind;
use crate::ir::input::MAX_EXPIRIES;
use crate::ir::input::MIN_DIVIDEND_EX_TIME;
use crate::ir::input::same_maturity;
use crate::ir::input::serialize_finite;
use crate::ir::spline::CallSpline;
use crate::ir::spline::ExpirySpline;
use crate::ir::spline::SplineSolution;
use crate::ir::spline::resolve_density;
use crate::ir::spline::valid_width;
use crate::pricing::american::validate_tree_steps;
use crate::pricing::surface::Surface;
use crate::pricing::surface::dividend_ratio;
use crate::pricing::surface::fill_missing_forwards;
use crate::pricing::surface::off_midpoint_log_jump;
use crate::pricing::surface::smooth_log_ratio;
use crate::support::error::Exn;
use crate::support::error::Result;
use crate::support::error::UnfoldError;
use crate::support::error::non_negative;
use crate::support::error::positive;

// ContractSpec already serializes all four fields. Only chain inputs may omit a style.
fn deserialize_spec<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> result::Result<ContractSpec, D::Error> {
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct SnapshotContractSpec {
        exercise: ExerciseStyle,
        underlying: UnderlyingKind,
        settlement: SettlementKind,
        premium_style: PremiumStyle,
    }
    let spec = SnapshotContractSpec::deserialize(d)?;
    ContractSpec::try_new(
        spec.exercise,
        spec.underlying,
        spec.settlement,
        spec.premium_style,
    )
    .map_err(|err| DeError::custom(err.message()))
}

/// Versioned fitted surface without derived values or query caches.
/// Deserialization checks syntax and domain types such as [`ContractSpec`],
/// without reconstructing or validating a [`Surface`].
///
/// Schema v1 stores `version`, contract `spec`, optional `spot`, the American
/// pricing floor `default_min_tree_steps`, normalized price tolerance `solver_tol`
/// and ordered `expiries`. Each row records `maturity` in years, optional `label`
/// and `delivery`, resolved `quote_selection` (`all` or `otm_only`) and `carry_source`
/// tagged by `kind`. Spot, `forward`, `prepaid_forward`, `quoted_strike_range` and
/// the published per-expiry dividend increment `dividend_pv_step` use price units;
/// an optional `dividend_ex_time` in years is emitted when a published dividend
/// falls off its window midpoint.
/// Linear contracts retain `prepaid_forward` and `discount_factor` even on margin.
/// `width` is reference volatility times the square root of maturity.
///
/// `breakpoints` are distinct, strictly increasing normalized strikes `K / F`
/// without repeated clamped endpoints. `controls` contains all `breakpoints.len() + 2`
/// normalized call cubic B-spline controls. `left_tail_put` is the normalized put
/// premium at the left join. `left_tail_alpha` and `right_tail_lambda` parameterize
/// the tails in normalized strike coordinates. Within a delivery the spline
/// interval may widen with maturity and neither tail parameter may increase.
///
/// Enable `serde_json`'s `float_roundtrip` feature for exact decimal round trips.
/// [`Surface::from_snapshot`] requires `default_min_tree_steps` in `2..=4096`.
/// Rust and Python support full `u64` counts for `parity_pairs`. For JavaScript
/// JSON numbers keep it in `0..=2^53 - 1`. On 32-bit Wasm it must fit in a `u32`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SurfaceSnapshot {
    version: u32,
    #[serde(deserialize_with = "deserialize_spec")]
    spec: ContractSpec,
    #[serde(serialize_with = "serialize_finite")]
    spot: Option<f64>,
    default_min_tree_steps: u64,
    #[serde(serialize_with = "serialize_finite")]
    solver_tol: f64,
    expiries: Vec<ExpirySnapshot>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ExpirySnapshot {
    #[serde(serialize_with = "serialize_finite")]
    maturity: f64,
    label: Option<String>,
    delivery: Option<String>,
    quote_selection: SnapshotQuoteSelection,
    #[serde(serialize_with = "serialize_finite")]
    forward: f64,
    #[serde(serialize_with = "serialize_finite")]
    prepaid_forward: Option<f64>,
    #[serde(serialize_with = "serialize_finite")]
    discount_factor: Option<f64>,
    #[serde(serialize_with = "serialize_finite")]
    dividend_pv_step: Option<f64>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        serialize_with = "serialize_finite"
    )]
    dividend_ex_time: Option<f64>,
    carry_source: SnapshotCarrySource,
    #[serde(serialize_with = "serialize_finite")]
    width: f64,
    #[serde(serialize_with = "serialize_range")]
    quoted_strike_range: Option<(f64, f64)>,
    #[serde(serialize_with = "serialize_values")]
    breakpoints: Vec<f64>,
    #[serde(serialize_with = "serialize_finite")]
    left_tail_alpha: f64,
    #[serde(serialize_with = "serialize_finite")]
    right_tail_lambda: f64,
    #[serde(serialize_with = "serialize_finite")]
    left_tail_put: f64,
    #[serde(serialize_with = "serialize_values")]
    controls: Vec<f64>,
}

fn serialize_range<S: Serializer>(
    range: &Option<(f64, f64)>,
    serializer: S,
) -> result::Result<S::Ok, S::Error> {
    if range.is_some_and(|(lo, hi)| !lo.is_finite() || !hi.is_finite()) {
        return Err(S::Error::custom("non-finite strike range"));
    }
    range.serialize(serializer)
}

fn serialize_values<S: Serializer>(
    values: &[f64],
    serializer: S,
) -> result::Result<S::Ok, S::Error> {
    if !values.iter().all(|v| v.is_finite()) {
        return Err(S::Error::custom("non-finite spline value"));
    }
    values.serialize(serializer)
}

// Empty struct variants enforce unknown-field checks even for fieldless sources.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum SnapshotCarrySource {
    JointFit {
        parity_pairs: u64,
        #[serde(serialize_with = "serialize_finite")]
        public_forward_weight: Option<f64>,
    },
    PublicForward {},
    InverseParity {},
    Interpolated {},
    FlatExtrapolation {},
    SpotReference {},
}

impl From<CarrySource> for SnapshotCarrySource {
    fn from(source: CarrySource) -> Self {
        match source {
            CarrySource::JointFit {
                parity_pairs,
                public_forward_weight,
            } => Self::JointFit {
                parity_pairs: parity_pairs as u64,
                public_forward_weight,
            },
            CarrySource::PublicForward => Self::PublicForward {},
            CarrySource::InverseParity => Self::InverseParity {},
            CarrySource::Interpolated => Self::Interpolated {},
            CarrySource::FlatExtrapolation => Self::FlatExtrapolation {},
            CarrySource::SpotReference => Self::SpotReference {},
        }
    }
}

impl ExpirySnapshot {
    fn source(&self, spec: ContractSpec, spot: Option<f64>) -> Result<CarrySource> {
        use SnapshotCarrySource::*;
        let inverse = spec.is_inverse();
        let allow_spot = spec.is_futures() || (inverse && spot.is_some());
        Ok(match self.carry_source {
            JointFit {
                parity_pairs,
                public_forward_weight,
            } if !inverse && (spec.is_futures() || public_forward_weight.is_none()) => {
                if let Some(w) = public_forward_weight {
                    non_negative("public_forward_weight", w)?;
                }
                let parity_pairs = usize::try_from(parity_pairs).map_err(|_| {
                    UnfoldError::invalid_input("parity_pairs exceeds platform size")
                })?;
                CarrySource::JointFit {
                    parity_pairs,
                    public_forward_weight,
                }
            }
            SpotReference {} if allow_spot => CarrySource::SpotReference,
            PublicForward {} if inverse => CarrySource::PublicForward,
            InverseParity {} if inverse => CarrySource::InverseParity,
            Interpolated {} if inverse => CarrySource::Interpolated,
            FlatExtrapolation {} if inverse => CarrySource::FlatExtrapolation,
            _ => bail!(UnfoldError::invalid_input("invalid carry source")),
        })
    }

    fn carry_snapshot(&self, spec: ContractSpec, spot: Option<f64>) -> Result<SnapshotExpiry<'_>> {
        Ok(SnapshotExpiry {
            maturity: self.maturity,
            label: self.label.as_deref(),
            delivery: self.delivery.as_deref(),
            quote_selection: self.quote_selection,
            forward: self.forward,
            prepaid_forward: self.prepaid_forward,
            discount_factor: self.discount_factor,
            dividend_pv_step: self.dividend_pv_step,
            dividend_ex_time: self.dividend_ex_time,
            source: self.source(spec, spot)?,
        })
    }

    fn into_spline(self) -> Result<ExpirySpline> {
        let invalid_range = |(lo, hi): (f64, f64)| !(lo > 0. && lo <= hi && hi.is_finite());
        if !valid_width(self.width) || self.quoted_strike_range.is_some_and(invalid_range) {
            bail!(UnfoldError::invalid_input("invalid width or range"));
        }
        let grid = &self.breakpoints;
        if grid.len() < 5
            || Layout::array::<[f64; 4]>(grid.len() - 1).is_err()
            || !(grid[0] > 0. && grid[0] < 1. && grid[grid.len() - 1] > 1.)
            || !grid.windows(2).all(|p| p[0] < p[1] && p[1].is_finite())
        {
            bail!(UnfoldError::invalid_input("invalid spline breakpoints"));
        }
        if !(self.controls.len() == grid.len() + 2
            && self.controls.iter().all(|v| v.is_finite())
            && self.left_tail_put.is_finite()
            && self.left_tail_alpha > 1.
            && self.left_tail_alpha.is_finite())
        {
            bail!(UnfoldError::invalid_input("invalid controls or tail"));
        }
        positive("right_tail_lambda", self.right_tail_lambda)?;
        let curve = CallSpline::from_controls(
            grid,
            self.controls,
            self.left_tail_put,
            self.left_tail_alpha,
            self.right_tail_lambda,
        );
        if !curve.pieces.iter().flatten().all(|x| x.is_finite()) {
            bail!(UnfoldError::invalid_input("non-finite spline coefficients"));
        }
        Ok(ExpirySpline {
            curve,
            width: self.width,
            quoted_strike_range: self.quoted_strike_range,
        })
    }
}

impl From<&Surface> for SurfaceSnapshot {
    fn from(surface: &Surface) -> Self {
        let carry = surface.carry();
        let linear = !surface.spec().is_inverse();
        let expiries = surface
            .slices()
            .iter()
            .enumerate()
            .map(|(j, slice)| {
                let curve = &slice.curve;
                let (left_tail_alpha, right_tail_lambda) = curve.tails();
                ExpirySnapshot {
                    maturity: carry.times[j],
                    label: carry.labels()[j].clone(),
                    delivery: carry.deliveries()[j].clone(),
                    quote_selection: surface.resolved_quote_selection()[j],
                    forward: carry.f[j],
                    // Margin contracts also price with the actual solver values.
                    prepaid_forward: linear.then(|| carry.a[j]),
                    discount_factor: linear.then(|| carry.d[j]),
                    dividend_pv_step: carry.dividend_pv_steps().map(|steps| steps[j]),
                    dividend_ex_time: carry.dividend_ex_time(j),
                    carry_source: carry.sources()[j].into(),
                    width: slice.width,
                    quoted_strike_range: slice.quoted_strike_range,
                    breakpoints: curve.breaks().to_vec(),
                    left_tail_alpha,
                    right_tail_lambda,
                    left_tail_put: curve.put,
                    controls: curve.controls().to_vec(),
                }
            })
            .collect();
        Self {
            version: Self::SCHEMA_VERSION,
            spec: surface.spec(),
            spot: carry.spot(),
            default_min_tree_steps: surface.default_min_tree_steps as u64,
            solver_tol: surface.solver_tol(),
            expiries,
        }
    }
}

/// Borrowed expiry carry fields extracted from a serialized surface snapshot.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SnapshotExpiry<'a> {
    pub maturity: f64,
    pub label: Option<&'a str>,
    pub delivery: Option<&'a str>,
    pub quote_selection: SnapshotQuoteSelection,
    pub forward: f64,
    pub prepaid_forward: Option<f64>,
    pub discount_factor: Option<f64>,
    pub dividend_pv_step: Option<f64>,
    pub dividend_ex_time: Option<f64>,
    pub source: CarrySource,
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

impl CarryCurve {
    fn has_finite_rates(&self) -> bool {
        self.r
            .iter()
            .chain(&self.q)
            .chain(&self.q_cont)
            .all(|x| x.is_finite())
    }

    pub(crate) fn from_snapshot(
        spec: ContractSpec,
        spot: Option<f64>,
        rows: &[SnapshotExpiry<'_>],
    ) -> Result<Self> {
        if let Some(value) = spot {
            positive("spot", value)?;
        }
        let entries = rows
            .iter()
            .enumerate()
            .map(|(j, e)| (j, e.maturity, e.label, e.delivery));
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
        if !curve.has_finite_rates() {
            bail!(UnfoldError::invalid_input("non-finite carry rates"));
        }
        Ok(curve)
    }
}

impl CarryInputs<'_> {
    fn restore_inverse(self) -> Result<CarryCurve> {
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
        Ok(nodes.inverse(spot))
    }

    fn restore_spot(self) -> Result<CarryCurve> {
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
                    || same_maturity(ex_time, start)
                    || same_maturity(ex_time, end)
                    || !(weight > 0.0 && weight < 1.0)
                {
                    bail!(UnfoldError::invalid_input("invalid dividend_ex_time"));
                }
            }
            steps.push(pv);
            ex_times.push(row.dividend_ex_time);
        }
        let schedule = DividendSchedule::from_published(&nodes.times, &discounts, steps, ex_times)?;
        schedule.validate_interpolation(&nodes.times, &discounts, &prepaid, spot)?;
        let names = vec![None; rows.len()];
        Ok(nodes.linear(names, discounts, prepaid, spot, Some(schedule)))
    }

    fn restore_futures(self) -> Result<CarryCurve> {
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
        Ok(nodes.linear(deliveries, discounts, prepaid, rows[0].forward, None))
    }
}

impl SurfaceSnapshot {
    /// Current wire format version.
    pub const SCHEMA_VERSION: u32 = 1;

    /// Version declared by the writer, possibly unsupported.
    pub fn schema_version(&self) -> u32 {
        self.version
    }

    fn validate_header(&self) -> Result<usize> {
        if self.version != Self::SCHEMA_VERSION {
            bail!(UnfoldError::invalid_input("unsupported version"));
        }
        if !(1..=MAX_EXPIRIES).contains(&self.expiries.len()) {
            bail!(UnfoldError::invalid_input("invalid snapshot expiry count"));
        }
        if !self.spec.allows_delivery_fallback()
            && self
                .expiries
                .iter()
                .any(|e| e.quote_selection != self.expiries[0].quote_selection)
        {
            bail!(UnfoldError::invalid_input(
                "inconsistent contract quote selection"
            ));
        }
        let steps = usize::try_from(self.default_min_tree_steps).map_err(|_| {
            UnfoldError::invalid_input("default_min_tree_steps exceeds platform size")
        })?;
        validate_tree_steps(steps)?;
        positive("solver_tol", self.solver_tol)?;
        let mut labels = BTreeSet::new();
        for row in &self.expiries {
            positive("maturity", row.maturity)?;
            positive("forward", row.forward)?;
            let label = row.label.as_deref();
            if label.is_some_and(|s| s.trim().is_empty() || !labels.insert(s)) {
                bail!(UnfoldError::invalid_input("invalid label"));
            }
            let invalid_delivery = |d: &str| !self.spec.is_futures() || d.trim().is_empty();
            if row.delivery.as_deref().is_some_and(invalid_delivery) {
                bail!(UnfoldError::invalid_input("invalid delivery"));
            }
        }
        for pair in self.expiries.windows(2) {
            let (a, b) = (pair[0].maturity, pair[1].maturity);
            if a >= b || same_maturity(a, b) {
                bail!(UnfoldError::invalid_input("invalid maturity order"));
            }
        }
        Ok(steps)
    }
}

impl TryFrom<SurfaceSnapshot> for Surface {
    type Error = Exn<UnfoldError>;
    fn try_from(snapshot: SurfaceSnapshot) -> Result<Self> {
        let steps = snapshot.validate_header()?;
        let spec = snapshot.spec;
        let expiries = snapshot.expiries;
        let carry_rows = expiries
            .iter()
            .map(|e| e.carry_snapshot(spec, snapshot.spot))
            .collect::<Result<Vec<_>>>()?;
        let carry = CarryCurve::from_snapshot(spec, snapshot.spot, &carry_rows)?;
        let selection = expiries.iter().map(|e| e.quote_selection).collect();
        let slices = expiries
            .into_iter()
            .map(ExpirySnapshot::into_spline)
            .collect::<Result<_>>()?;
        let spline = SplineSolution { slices };
        let mut surface = Self::new(spline, carry, spec, selection, steps, snapshot.solver_tol);
        surface.refine_exercise = spec.is_american();
        surface.validate_curves()?;
        surface.validate_delivery_clocks_and_tails()?;
        Ok(surface)
    }
}

impl Surface {
    /// Export fitted values without serializing caches.
    pub fn to_snapshot(&self) -> SurfaceSnapshot {
        self.into()
    }

    /// Restore a supported, consistent snapshot without refitting.
    /// Restoration enforces a minimum curve safety standard. Surfaces that fail
    /// shape audits may not be restorable.
    /// Returns [`InvalidInput`](crate::ErrorKind::InvalidInput) for unsupported
    /// versions or inconsistent data. This does not run a calendar or American audit.
    pub fn from_snapshot(snapshot: SurfaceSnapshot) -> Result<Self> {
        snapshot.try_into()
    }

    fn validate_curves(&self) -> Result<()> {
        // Reject disconnected or economically unusable curves, leaving tighter
        // tolerances and cross-expiry comparisons to audit_surface.
        // Each derivative divides by another knot spacing and amplifies rounding.
        const PRICE_JOIN: f64 = 1e-6;
        const SLOPE_JOIN: f64 = 1e-5;
        const DENSITY_JOIN: f64 = 1e-4;
        const SLOPE_SLACK: f64 = 1e-2;
        for (j, expiry) in self.expiries().enumerate() {
            let curve = self.curve(j);
            let m = curve.measure();
            let forward = expiry.forward();
            let distribution = expiry.distribution();
            let representable = |u: f64| {
                let strike = u * forward;
                strike > 0.
                    && strike.is_finite()
                    && (curve.density(u) / forward).is_finite()
                    && (distribution.normalized().density(u) / forward).is_finite()
            };
            if !m.all_finite
                || m.unbounded_negative_left_tail
                || self.resolve_zero(m.min_premium) < 0.
                || resolve_density(m.min_density) < 0.
                || m.join_price_error > PRICE_JOIN
                || m.join_slope_error > SLOPE_JOIN
                || m.join_density_error > DENSITY_JOIN
                || m.min_slope < -1. - SLOPE_SLACK
                || m.max_slope > SLOPE_SLACK
                || !(0.9..=1.1).contains(&m.mass)
                || !(0.5..=1.5).contains(&m.mean)
                || !forward.recip().is_finite()
                || !representable(1.)
                || !curve.breaks().iter().copied().all(representable)
                || !expiry
                    .checked_total_mass()
                    .is_ok_and(|v| v.is_finite() && v > 0.)
                // The smallest quantile can be finite only in log units.
                || distribution.log_returns().quantile(f64::from_bits(1)).is_none()
                || distribution.quantile(1. - f64::EPSILON / 2.).is_none()
            {
                bail!(UnfoldError::invalid_input("unsafe curve").with_expiry_indices(vec![j]));
            }
        }
        Ok(())
    }

    fn validate_delivery_clocks_and_tails(&self) -> Result<()> {
        let selection = self.resolved_quote_selection();
        for pair in self.carry().calendar.pairs() {
            let (i, j) = (pair.earlier(), pair.later());
            if selection[i] != selection[j] || !self.curve(i).nests_within(self.curve(j)) {
                bail!(
                    UnfoldError::invalid_input("inconsistent delivery").with_expiry_indices([i, j])
                );
            }
        }
        for group in self.carry().calendar.groups() {
            let indices = group.expiries();
            let clock = self.increasing_atm_variances(indices.iter().copied());
            if !clock.iter().all(|v| v.is_finite())
                || !clock.windows(2).all(|p| p[0] < p[1])
                || (indices.len() > 1 && self.variance_clock(indices, &clock).is_none())
            {
                bail!(UnfoldError::invalid_input("invalid variance clock"));
            }
        }
        if self.spec().is_american() {
            for group in self.carry().calendar.groups() {
                let clock = self.tree_clock_for(group.id());
                if !clock.variances.iter().all(|v| v.is_finite())
                    || !clock.variances.windows(2).all(|p| p[0] < p[1])
                {
                    bail!(UnfoldError::invalid_input("invalid tree variance clock"));
                }
            }
        }
        Ok(())
    }
}

impl DividendSchedule {
    /// Check the interpolated forward and yield on both sides of each dividend jump.
    fn validate_interpolation(
        &self,
        times: &[f64],
        discounts: &[f64],
        prepaid: &[f64],
        spot: f64,
    ) -> Result<()> {
        for (j, &pv) in self.pv_steps.iter().enumerate().filter(|&(_, pv)| *pv > 0.) {
            let left = j.checked_sub(1).map_or(spot, |i| prepaid[i]);
            let right = prepaid[j];
            let start = j.checked_sub(1).map_or(0.0, |i| times[i]);
            let midpoint = start.midpoint(times[j]);
            let timing = dividend_timing(times, discounts, j, self.ex_times[j]);
            // Adjacent floats have no interior query. Listed times use exact nodes.
            if timing.weight == 0. || timing.weight == 1. {
                continue;
            }
            let smooth = smooth_log_ratio(left, right, spot, timing.weight);
            let jump = match self.ex_times[j] {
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
        let mut totals = self.published.iter().zip(prepaid);
        if totals.any(|(&pv, a)| pv >= spot || !(a + pv).is_finite()) {
            exn::bail!(UnfoldError::invalid_input("invalid dividend schedule"));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use approx::assert_relative_eq;

    use super::*;
    use crate::ExerciseStyle::American;
    use crate::support::testing::load_fixture;

    #[test]
    fn tree_and_dividends_follow_the_same_exponential_curve_across_gaps() -> crate::Result<()> {
        let times = [0., 1., 3., 4.];
        // The steep curve has two adjacent knots whose product underflows.
        for base in [0.5_f64, 1e-70] {
            let discount = |t| base.powf(t);
            let rows =
                [(1., 90., 10.), (3., 90., 0.), (4., 85., 5.)].map(|(t, a, pv)| SnapshotExpiry {
                    maturity: t,
                    label: None,
                    delivery: None,
                    quote_selection: SnapshotQuoteSelection::All,
                    forward: a / discount(t),
                    prepaid_forward: Some(a),
                    discount_factor: Some(discount(t)),
                    dividend_pv_step: Some(pv),
                    dividend_ex_time: None,
                    source: CarrySource::JointFit {
                        parity_pairs: 2,
                        public_forward_weight: None,
                    },
                });
            let curve =
                CarryCurve::from_snapshot(ContractSpec::linear_spot(American), Some(100.), &rows)?;
            let tree = curve.tree_schedule(&times);
            let events = curve.dividends().unwrap();
            assert_eq!(events.len(), 2);
            for (event, (time, pv)) in events.iter().zip([(0.5, 10.), (3.5, 5.)]) {
                assert_eq!(event.estimated_time, time);
                assert_relative_eq!(
                    event.estimated_cash,
                    pv / discount(time),
                    max_relative = 1e-12
                );
            }
            for t in [0.5, 1., 1.5, 3., 3.5, 4.] {
                let d = curve.interpolate(t)?.discount_factor.unwrap();
                assert_relative_eq!(d, discount(t), epsilon = 0., max_relative = 1e-12);
                assert_relative_eq!(
                    tree.discount(t),
                    discount(t),
                    epsilon = 0.,
                    max_relative = 1e-12
                );
            }
        }
        Ok(())
    }

    #[test]
    fn nonfinite_values_never_become_json_null() -> crate::Result<()> {
        let fit = crate::unfold(&load_fixture("ext_bimodal_event"))?;
        let mut snapshot = fit.surface.to_snapshot();
        let joint = |weight| SnapshotCarrySource::JointFit {
            parity_pairs: 1,
            public_forward_weight: Some(weight),
        };
        Surface::from_snapshot(snapshot.clone())?;
        let reject = |corrupt: &dyn Fn(&mut SurfaceSnapshot)| {
            let mut invalid = snapshot.clone();
            corrupt(&mut invalid);
            assert!(serde_json::to_string(&invalid).is_err());
            assert_eq!(
                Surface::from_snapshot(invalid).unwrap_err().kind(),
                crate::ErrorKind::InvalidInput
            );
        };
        reject(&|s| s.solver_tol = f64::NAN);
        reject(&|s| s.spot = Some(f64::INFINITY));

        reject(&|s| s.expiries[0].breakpoints[0] = f64::INFINITY);
        reject(&|s| s.expiries[0].quoted_strike_range = Some((f64::NAN, 2.)));
        reject(&|s| s.expiries[0].controls[0] = f64::NAN);
        reject(&|s| s.expiries[0].left_tail_put = f64::NEG_INFINITY);
        reject(&|s| s.expiries[0].quoted_strike_range = Some((1., f64::INFINITY)));
        reject(&|s| s.expiries[0].dividend_ex_time = Some(f64::NAN));
        snapshot = crate::unfold(&load_fixture("syn_futures_style_margin"))?
            .surface
            .to_snapshot();
        snapshot.expiries[0].carry_source = joint(1.0);
        assert!(serde_json::to_string(&snapshot).is_ok());
        Surface::from_snapshot(snapshot.clone())?;
        snapshot.expiries[0].carry_source = joint(f64::NAN);
        assert!(serde_json::to_string(&snapshot).is_err());
        assert_eq!(
            Surface::from_snapshot(snapshot).unwrap_err().kind(),
            crate::ErrorKind::InvalidInput
        );
        Ok(())
    }
}
