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

//! Serializable carry data borrowed only while a host copies the result.

use serde::Serialize;
pub use unfold_core::DividendPolicy;

/// Owned host arguments for both interpolation entry points.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OwnedCarryQuery {
    pub delivery: Option<String>,
    pub dividends: DividendPolicy,
}

impl OwnedCarryQuery {
    pub fn new(delivery: Option<String>, dividends: &str) -> Result<Self, &'static str> {
        let dividends = match dividends {
            "smooth" => DividendPolicy::Smooth,
            "discrete_at_estimated_time" => DividendPolicy::DiscreteAtEstimatedTime,
            _ => return Err("dividends must be 'smooth' or 'discrete_at_estimated_time'"),
        };
        Ok(Self {
            delivery,
            dividends,
        })
    }

    pub fn as_query(&self) -> unfold_core::CarryQuery<'_> {
        unfold_core::CarryQuery {
            delivery: self.delivery.as_deref(),
            dividends: self.dividends,
        }
    }
}

#[derive(Debug, Serialize)]
pub struct CarryPoint {
    pub maturity: f64,
    pub forward: f64,
    pub discount_factor: Option<f64>,
    pub prepaid_forward: Option<f64>,
    pub zero_rate: Option<f64>,
    pub implied_yield: Option<f64>,
}

impl From<unfold_core::CarryPoint> for CarryPoint {
    fn from(point: unfold_core::CarryPoint) -> Self {
        Self {
            maturity: point.maturity,
            forward: point.forward,
            discount_factor: point.discount_factor,
            prepaid_forward: point.prepaid_forward,
            zero_rate: point.zero_rate,
            implied_yield: point.implied_yield,
        }
    }
}

/// Columns share the core's maturity order. Dividend events have a separate timeline.
#[derive(Debug, Serialize)]
pub struct CarryCurve<'a> {
    pub labels: &'a [Option<String>],
    pub deliveries: &'a [Option<String>],
    pub maturities: &'a [f64],
    pub spot: Option<f64>,
    pub forwards: &'a [f64],
    pub discount_factors: Option<&'a [f64]>,
    pub prepaid_forwards: Option<&'a [f64]>,
    pub zero_rates: Option<&'a [f64]>,
    pub implied_yields: Option<&'a [f64]>,
    pub dividends: Option<Vec<ImpliedDividend>>,
    pub sources: Vec<CarrySource>,
}

impl<'a> From<&'a unfold_core::CarryCurve> for CarryCurve<'a> {
    fn from(c: &'a unfold_core::CarryCurve) -> Self {
        Self {
            labels: c.labels(),
            deliveries: c.deliveries(),
            maturities: c.maturities(),
            spot: c.spot(),
            forwards: c.forwards(),
            discount_factors: c.discount_factors(),
            prepaid_forwards: c.prepaid_forwards(),
            zero_rates: c.zero_rates(),
            implied_yields: c.implied_yields(),
            dividends: c
                .dividends()
                .map(|events| events.iter().map(ImpliedDividend::from).collect()),
            sources: c.sources().iter().copied().map(CarrySource::from).collect(),
        }
    }
}

/// The midpoint and cash estimate come directly from the core's fitted window.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct ImpliedDividend {
    pub earliest: f64,
    pub latest: f64,
    pub estimated_time: f64,
    pub present_value: f64,
    pub estimated_cash: f64,
}

impl From<&unfold_core::ImpliedDividend> for ImpliedDividend {
    fn from(event: &unfold_core::ImpliedDividend) -> Self {
        Self {
            earliest: event.earliest,
            latest: event.latest,
            estimated_time: event.estimated_time,
            present_value: event.present_value,
            estimated_cash: event.estimated_cash,
        }
    }
}

/// The two optional fields belong to joint fits. A zero weight stays distinct from absence.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct CarrySource {
    pub kind: &'static str,
    pub parity_pairs: Option<usize>,
    pub public_forward_weight: Option<f64>,
}

impl From<unfold_core::CarrySource> for CarrySource {
    fn from(source: unfold_core::CarrySource) -> Self {
        use unfold_core::CarrySource as Source;

        let kind = match source {
            Source::JointFit {
                parity_pairs,
                public_forward_weight,
            } => {
                return Self {
                    kind: "joint_fit",
                    parity_pairs: Some(parity_pairs),
                    public_forward_weight,
                };
            }
            Source::PublicForward => "public_forward",
            Source::InverseParity => "inverse_parity",
            Source::Interpolated => "interpolated",
            Source::FlatExtrapolation => "flat_extrapolation",
            Source::SpotReference => "spot_reference",
        };
        Self {
            kind,
            parity_pairs: None,
            public_forward_weight: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use unfold_core::CarrySource as Source;

    use super::CarrySource;

    #[test]
    fn zero_is_distinct_from_an_absent_forward_weight() {
        for weight in [None, Some(0.0), Some(5000.0)] {
            let source = CarrySource::from(Source::JointFit {
                parity_pairs: 0,
                public_forward_weight: weight,
            });
            assert_eq!(source.kind, "joint_fit");
            assert_eq!(source.parity_pairs, Some(0));
            assert_eq!(source.public_forward_weight, weight);
        }
    }

    #[test]
    fn inverse_sources_have_no_joint_fit_data() {
        for (source, kind) in [
            (Source::PublicForward, "public_forward"),
            (Source::InverseParity, "inverse_parity"),
            (Source::Interpolated, "interpolated"),
            (Source::FlatExtrapolation, "flat_extrapolation"),
            (Source::SpotReference, "spot_reference"),
        ] {
            assert_eq!(
                CarrySource::from(source),
                CarrySource {
                    kind,
                    parity_pairs: None,
                    public_forward_weight: None
                },
            );
        }
    }
}
