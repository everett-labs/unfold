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

//! Versioned [`SurfaceSnapshot`] wire format and export. Deserialization checks
//! wire syntax and domain types such as [`ContractSpec`] without reconstructing
//! or validating a [`Surface`].

use serde::Deserialize;
use serde::Serialize;
use serde::Serializer;
use serde::ser::Error;

use super::Surface;
use crate::CarrySource;
use crate::ContractSpec;
use crate::chain::serialize_finite;
use crate::engine::ResolvedQuoteSelection as SnapshotQuoteSelection;

/// Versioned fitted surface without derived values or query caches.
/// Deserialization checks syntax and domain types such as [`ContractSpec`],
/// without reconstructing or validating a [`Surface`].
///
/// Schema v1 stores `version`, contract `spec`, optional `spot`, the American
/// pricing floor `default_min_tree_steps`, normalized price tolerance `solver_tol`
/// and ordered `expiries`. Each row records `maturity` in years, optional `label`
/// and `delivery`, resolved `quote_selection` (`all` or `otm_only`) and `carry_source`
/// tagged by `kind`. Spot, `forward`, `prepaid_forward`, `quoted_strike_range` and
/// the published per-expiry dividend increment `dividend_pv_step` use price units.
/// Linear contracts retain `prepaid_forward` and `discount_factor` even on margin.
/// `width` is reference volatility times the square root of maturity.
///
/// `breakpoints` are distinct, strictly increasing normalized strikes `K / F`
/// without repeated clamped endpoints. `controls` contains all `breakpoints.len() + 2`
/// normalized call cubic B-spline controls. `left_tail_put` is the normalized put
/// premium at the left join. `left_tail_alpha` and `right_tail_lambda` parameterize
/// the tails in normalized strike coordinates.
///
/// Enable `serde_json`'s `float_roundtrip` feature for exact decimal round trips.
/// Rust and Python support full `u64` counts. For JavaScript JSON numbers keep
/// `default_min_tree_steps` and `parity_pairs` in `0..=2^53 - 1`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SurfaceSnapshot {
    version: u32,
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
) -> std::result::Result<S::Ok, S::Error> {
    if range.is_some_and(|(lo, hi)| !lo.is_finite() || !hi.is_finite()) {
        return Err(S::Error::custom("non-finite strike range"));
    }
    range.serialize(serializer)
}

fn serialize_values<S: Serializer>(
    values: &[f64],
    serializer: S,
) -> std::result::Result<S::Ok, S::Error> {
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

impl From<&Surface> for SurfaceSnapshot {
    fn from(surface: &Surface) -> Self {
        let carry = surface.carry();
        let linear = !surface.spec.is_inverse();
        let expiries = surface
            .curves
            .iter()
            .enumerate()
            .map(|(j, curve)| {
                let (left_tail_alpha, right_tail_lambda) = curve.tails();
                ExpirySnapshot {
                    maturity: carry.times[j],
                    label: carry.labels()[j].clone(),
                    delivery: carry.deliveries()[j].clone(),
                    quote_selection: surface.quote_selection[j],
                    forward: carry.f[j],
                    // Margin contracts also price with the actual solver values.
                    prepaid_forward: linear.then(|| carry.a[j]),
                    discount_factor: linear.then(|| carry.d[j]),
                    dividend_pv_step: carry.dividend_pv_steps().map(|steps| steps[j]),
                    carry_source: carry.sources()[j].into(),
                    width: surface.widths[j],
                    quoted_strike_range: surface.quoted_strike_ranges[j],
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
            spec: surface.spec,
            spot: carry.spot(),
            default_min_tree_steps: surface.default_min_tree_steps as u64,
            solver_tol: surface.solver_tol,
            expiries,
        }
    }
}

impl SurfaceSnapshot {
    /// Current wire format version.
    pub const SCHEMA_VERSION: u32 = 1;

    /// Version declared by the writer, possibly unsupported.
    pub fn schema_version(&self) -> u32 {
        self.version
    }
}

impl Surface {
    /// Export fitted values without serializing caches.
    pub fn to_snapshot(&self) -> SurfaceSnapshot {
        self.into()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spline_qp::tests::load_fixture;

    #[test]
    fn nonfinite_values_never_become_json_null() -> crate::Result<()> {
        let fit = crate::unfold(&load_fixture("ext_bimodal_event"))?;
        let mut snapshot = fit.surface.to_snapshot();
        let joint = |weight| SnapshotCarrySource::JointFit {
            parity_pairs: 1,
            public_forward_weight: Some(weight),
        };
        snapshot.expiries[0].carry_source = joint(1.0);
        assert!(serde_json::to_string(&snapshot).is_ok());
        let reject = |corrupt: &dyn Fn(&mut SurfaceSnapshot)| {
            let mut invalid = snapshot.clone();
            corrupt(&mut invalid);
            assert!(serde_json::to_string(&invalid).is_err());
        };
        reject(&|s| s.solver_tol = f64::NAN);
        reject(&|s| s.spot = Some(f64::INFINITY));
        reject(&|s| s.expiries[0].carry_source = joint(f64::NAN));
        reject(&|s| s.expiries[0].breakpoints[0] = f64::INFINITY);
        reject(&|s| s.expiries[0].quoted_strike_range = Some((f64::NAN, 2.)));
        reject(&|s| s.expiries[0].controls[0] = f64::NAN);
        reject(&|s| s.expiries[0].left_tail_put = f64::NEG_INFINITY);
        reject(&|s| s.expiries[0].quoted_strike_range = Some((1., f64::INFINITY)));
        Ok(())
    }
}
