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
//! or validating a [`Surface`](crate::Surface).

use std::alloc::Layout;
use std::collections::BTreeSet;
use std::result;

use exn::bail;
use serde::Deserialize;
use serde::Serialize;
use serde::Serializer;
use serde::de::Error as DeError;
use serde::ser::Error;

use crate::ir::carry::CarrySource;
use crate::ir::chain::MAX_EXPIRIES;
use crate::ir::chain::same_maturity;
use crate::ir::contract::ContractSpec;
use crate::ir::contract::ExerciseStyle;
use crate::ir::contract::PremiumStyle;
use crate::ir::contract::ResolvedQuoteSelection as SnapshotQuoteSelection;
use crate::ir::contract::SettlementKind;
use crate::ir::contract::UnderlyingKind;
use crate::ir::spline::CallSpline;
use crate::ir::spline::ExpirySpline;
use crate::ir::spline::SplineSolution;
use crate::ir::spline::valid_width;
use crate::ir::surface::FittedSurface;
use crate::ir::surface::SurfaceRef;
use crate::pricing::american::validate_tree_steps;
use crate::snapshot::carry::SnapshotExpiry;
use crate::snapshot::carry::restore_carry;
use crate::support::error::Result;
use crate::support::error::UnfoldError;
use crate::support::error::non_negative;
use crate::support::error::positive;
use crate::support::numerics::serialize_finite;

/// Versioned fitted surface without derived values or query caches.
/// Deserialization checks syntax and domain types such as [`ContractSpec`],
/// without reconstructing or validating a [`Surface`](crate::Surface).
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
/// [`Surface::from_snapshot`](crate::Surface::from_snapshot) requires `default_min_tree_steps` in
/// `2..=4096`. Rust and Python support full `u64` counts for `parity_pairs`. For JavaScript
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

impl SurfaceSnapshot {
    /// Current wire format version.
    pub const SCHEMA_VERSION: u32 = 1;

    /// Version declared by the writer, possibly unsupported.
    pub fn schema_version(&self) -> u32 {
        self.version
    }

    pub(crate) fn export(data: SurfaceRef<'_>, default_min_tree_steps: usize) -> Self {
        let carry = data.carry();
        let linear = !data.spec().is_inverse();
        let expiries = data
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
                    quote_selection: data.resolved_quote_selection()[j],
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
            spec: data.spec(),
            spot: carry.spot(),
            default_min_tree_steps: default_min_tree_steps as u64,
            solver_tol: data.solver_tol(),
            expiries,
        }
    }

    pub(crate) fn restore(self) -> Result<(FittedSurface, usize)> {
        let steps = self.validate_header()?;
        let spec = self.spec;
        let expiries = self.expiries;
        let carry_rows = expiries
            .iter()
            .map(|e| e.carry_snapshot(spec, self.spot))
            .collect::<Result<Vec<_>>>()?;
        let carry = restore_carry(spec, self.spot, &carry_rows)?;
        let selection = expiries.iter().map(|e| e.quote_selection).collect();
        let slices = expiries
            .into_iter()
            .map(ExpirySnapshot::into_spline)
            .collect::<Result<_>>()?;
        let spline = SplineSolution { slices };
        Ok((
            FittedSurface::new(spline, carry, spec, selection, self.solver_tol),
            steps,
        ))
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

#[cfg(test)]
mod tests {
    use approx::assert_relative_eq;

    use super::*;
    use crate::ExerciseStyle::American;
    use crate::Surface;
    use crate::pricing::american::tree_schedule;
    use crate::query::carry::interpolate;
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
            let curve = restore_carry(ContractSpec::linear_spot(American), Some(100.), &rows)?;
            let tree = tree_schedule(&curve, &times);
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
                let d = interpolate(&curve, t)?.discount_factor.unwrap();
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
