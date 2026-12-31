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

//! Read-only views. Each expiry owns a handle to the immutable surface.

use std::sync::Arc;

use pyo3::exceptions::PyOverflowError;
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::PyBool;
use pyo3::types::PyDict;
use pyo3::types::PyType;
use pythonize::pythonize;
use self_cell::self_cell;
use unfold_bindings::CarryCurve;
use unfold_bindings::CarryPoint;
use unfold_bindings::CarrySource;
use unfold_core::InterpolatedExpiry as CoreExpiry;

use crate::distribution::Distribution;
use crate::distribution::Source;
use crate::error::python_error;
use crate::evaluate::evaluate as evaluate_columns;
use crate::input::Number;
use crate::input::carry_query;
use crate::input::delta_basis;
use crate::input::kind as parse_kind;
use crate::input::snapshot as parse_snapshot;
use crate::pricer::Pricer;
use crate::pricer::prices;

/// The fitted surface, with expiries in increasing maturity order.
#[pyclass(frozen, module = "unfold_py")]
#[derive(Clone)]
pub(crate) struct Surface(pub(crate) Arc<unfold_core::Surface>);

impl Surface {
    pub(crate) fn new(surface: unfold_core::Surface) -> Self {
        Self(Arc::new(surface))
    }

    fn at(&self, index: usize) -> Option<Expiry> {
        FittedExpiryCell::try_new(self.clone(), |surface| surface.0.expiry(index).ok_or(()))
            .ok()
            .map(|cell| Expiry {
                cell: Arc::new(cell),
                index,
            })
    }
}

#[pymethods]
impl Surface {
    /// Export an independent, JSON-compatible schema v1 dictionary without fit reports.
    fn to_snapshot<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        Ok(pythonize(py, &self.0.to_snapshot())?)
    }

    /// Validate a snapshot dictionary and restore a new surface without refitting.
    #[classmethod]
    fn from_snapshot(
        _cls: &Bound<'_, PyType>,
        py: Python<'_>,
        snapshot: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let snapshot = parse_snapshot(snapshot)?;
        py.detach(|| unfold_core::Surface::from_snapshot(snapshot))
            .map(Self::new)
            .map_err(python_error)
    }

    /// Return the expiry at a zero-based index, or None if out of range.
    fn expiry(&self, index: &Bound<'_, PyAny>) -> PyResult<Option<Expiry>> {
        if index.is_instance_of::<PyBool>() {
            return Ok(None);
        }
        let i = match index.extract::<usize>() {
            Err(err)
                if err.is_instance_of::<PyOverflowError>(index.py())
                    || err.is_instance_of::<PyTypeError>(index.py()) =>
            {
                return Ok(None);
            }
            other => other?,
        };
        Ok(self.at(i))
    }

    /// Exact, case-sensitive lookup. Unlabelled expiries are skipped.
    fn expiry_by_label(&self, label: Option<&str>) -> Option<Expiry> {
        let label = label?;
        self.0
            .expiries()
            .position(|e| e.label() == Some(label))
            .and_then(|i| self.at(i))
    }

    /// A fresh list in increasing maturity order.
    #[getter]
    fn expiries(&self) -> Vec<Expiry> {
        (0..self.0.n_expiries())
            .filter_map(|i| self.at(i))
            .collect()
    }

    /// An immutable snapshot of the carry columns and inferred dividend windows.
    #[getter]
    fn carry<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let curve = CarryCurve::from(self.0.carry());
        py.import("unfold_py._reports")?
            .call_method1("carry_curve", (pythonize(py, &curve)?, self.clone()))
    }

    #[pyo3(signature = (maturity, *, delivery=None, dividends="smooth"))]
    fn _interpolate_carry<'py>(
        &self,
        py: Python<'py>,
        maturity: Number,
        delivery: Option<String>,
        dividends: &str,
    ) -> PyResult<Bound<'py, PyAny>> {
        let query = carry_query(delivery, dividends)?;
        let point = self
            .0
            .carry()
            .interpolate_with(maturity.0, query.as_query())
            .map_err(python_error)?;
        carry_point(py, point)
    }

    /// Interpolate a European view at a positive maturity in years.
    #[pyo3(signature = (maturity, *, delivery=None, dividends="smooth"))]
    fn interpolate_expiry(
        &self,
        maturity: Number,
        delivery: Option<String>,
        dividends: &str,
    ) -> PyResult<InterpolatedExpiry> {
        let query = carry_query(delivery, dividends)?;
        let cell = ExpiryCell::try_new(self.clone(), |surface| {
            surface
                .0
                .interpolate_expiry_with(maturity.0, query.as_query())
        })
        .map_err(python_error)?;
        Ok(InterpolatedExpiry(Arc::new(cell)))
    }

    /// Resolved contract conventions, including premium style.
    #[getter]
    fn spec<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        Ok(pythonize(py, &self.0.spec())?)
    }

    /// The fitting and scoring rule. ``contract_default`` means deliveries use different rules.
    #[getter]
    fn quote_selection(&self) -> &'static str {
        unfold_bindings::quote_selection(&self.0)
    }
}

/// Annualized variance contributions inside and outside the quoted strike span.
#[pyclass(frozen, get_all, module = "unfold_py")]
#[derive(Clone)]
pub(crate) struct VarianceBreakdown {
    quoted: f64,
    left_tail: f64,
    right_tail: f64,
}

/// Annualized model-free implied variance from the European-equivalent distribution.
#[pyclass(frozen, get_all, module = "unfold_py")]
pub(crate) struct ModelFreeVariance {
    variance: f64,
    vol: f64,
    quoted_vol: Option<f64>,
    tail_share: Option<f64>,
    breakdown: Option<VarianceBreakdown>,
}

impl From<unfold_core::ModelFreeVariance> for ModelFreeVariance {
    fn from(value: unfold_core::ModelFreeVariance) -> Self {
        let value = unfold_bindings::ModelFreeVariance::from(value);
        Self {
            variance: value.variance,
            vol: value.vol,
            quoted_vol: value.quoted_vol,
            tail_share: value.tail_share,
            breakdown: value.breakdown.map(|b| VarianceBreakdown {
                quoted: b.quoted,
                left_tail: b.left_tail,
                right_tail: b.right_tail,
            }),
        }
    }
}

// Keep each numeric getter paired with the same-named core field.
macro_rules! basis_result {
    (#[doc = $doc:literal] $name:ident { $($field:ident),+ $(,)? }) => {
        #[doc = $doc]
        #[pyclass(frozen, get_all, module = "unfold_py")]
        #[derive(Clone)]
        pub(crate) struct $name {
            basis: &'static str,
            $($field: f64,)+
        }

        impl From<unfold_core::$name> for $name {
            fn from(value: unfold_core::$name) -> Self {
                Self {
                    basis: unfold_bindings::delta_basis_name(value.basis),
                    $($field: value.$field,)+
                }
            }
        }
    };
}

basis_result! {
    /// A strict smile point with the signed Black delta achieved at its strike.
    DeltaPoint { strike, iv, delta }
}

basis_result! {
    /// Fixed-IV Black Greeks in decimal volatility and years. Inverse contracts use quote value.
    BlackGreeks { iv, delta, gamma, vega, theta, vanna, volga, premium_adjusted_delta }
}

basis_result! {
    /// Sticky-moneyness sensitivities of the fitted European-equivalent curve.
    SurfaceGreeks { sticky_moneyness_delta, sticky_moneyness_gamma }
}

/// Strike derivatives in native premium units, including coin units for inverse contracts.
#[pyclass(frozen, get_all, module = "unfold_py")]
#[derive(Clone)]
pub(crate) struct DualGreeks {
    delta: f64,
    gamma: f64,
}

impl From<unfold_core::DualGreeks> for DualGreeks {
    fn from(value: unfold_core::DualGreeks) -> Self {
        Self {
            delta: value.delta,
            gamma: value.gamma,
        }
    }
}

type CoreFittedExpiry<'a> = unfold_core::Expiry<'a>;

self_cell!(
    struct FittedExpiryCell {
        owner: Surface,
        #[covariant]
        dependent: CoreFittedExpiry,
    }
);

/// Prices, implied volatility and distribution at one fitted maturity.
#[pyclass(frozen, module = "unfold_py")]
#[derive(Clone)]
pub(crate) struct Expiry {
    cell: Arc<FittedExpiryCell>,
    index: usize,
}

impl Expiry {
    pub(crate) fn view(&self) -> unfold_core::Expiry<'_> {
        *self.cell.borrow_dependent()
    }
}

#[pymethods]
impl Expiry {
    /// The futures delivery identifier, or None if omitted.
    #[getter]
    fn delivery(&self) -> Option<&str> {
        self.view().delivery()
    }

    /// The input label for this expiry, or None if no label was supplied.
    #[getter]
    fn label(&self) -> Option<&str> {
        self.view().label()
    }

    /// Time to expiry in years.
    #[getter]
    fn maturity(&self) -> f64 {
        self.view().maturity()
    }

    /// Forward in the same units as the strike.
    #[getter]
    fn forward(&self) -> f64 {
        self.view().forward()
    }

    /// Lowest and highest strikes with selected two-sided quotes, or None if absent.
    #[getter]
    fn quoted_strike_range(&self) -> Option<(f64, f64)> {
        self.view().quoted_strike_range()
    }

    /// Discount factor for upfront linear contracts, otherwise None.
    #[getter]
    fn discount_factor(&self) -> Option<f64> {
        self.view().discount_factor()
    }

    /// Discounted forward for upfront linear contracts, otherwise None.
    #[getter]
    fn prepaid_forward(&self) -> Option<f64> {
        self.view().prepaid_forward()
    }

    /// Total yield including discrete dividends, available for linear spot only.
    #[getter]
    fn implied_yield(&self) -> Option<f64> {
        self.view().implied_yield()
    }

    /// How the forward was obtained for this maturity.
    #[getter]
    fn carry_source<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let source = CarrySource::from(self.view().carry_source());
        let fields = pythonize(py, &source)?.cast_into::<PyDict>()?;
        py.import("unfold_py._reports")?
            .getattr("CarrySource")?
            .call((), Some(&fields))
    }

    /// Continuously compounded zero rate as a decimal, or None.
    #[getter]
    fn zero_rate(&self) -> Option<f64> {
        self.view().zero_rate()
    }

    /// Annualized implied volatility at the forward as a decimal, or None.
    #[getter]
    fn atm_iv(&self) -> Option<f64> {
        self.view().atm_iv()
    }

    /// Total implied variance at the forward, or None if strict IV is unavailable.
    #[getter]
    fn atm_total_variance(&self) -> Option<f64> {
        self.view().atm_total_variance()
    }

    /// Create a reusable pricer. Omit min_tree_steps to use the fitted minimum.
    #[pyo3(signature = (*, min_tree_steps=None))]
    fn pricer(&self, min_tree_steps: Option<Number<usize>>) -> PyResult<Pricer> {
        Pricer::new(self.clone(), min_tree_steps.map(|s| s.0))
    }

    /// Premium in contract units under the fitted exercise convention.
    fn price(&self, py: Python<'_>, kind: &str, strike: Number) -> PyResult<f64> {
        let kind = parse_kind(kind, "kind")?;
        py.detach(|| self.view().price(kind, strike.0))
            .map_err(python_error)
    }

    /// Price (kind, strike) tuples in input order, including repeated contracts.
    fn prices(&self, contracts: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
        prices(&self.view().pricer(), contracts)
    }

    /// Premium under European exercise, including for American contracts.
    fn european_price(&self, kind: &str, strike: Number) -> PyResult<f64> {
        self.view()
            .european_price(parse_kind(kind, "kind")?, strike.0)
            .map_err(python_error)
    }

    /// Price less the European price, including any intrinsic value floor.
    fn early_exercise_premium(&self, py: Python<'_>, kind: &str, strike: Number) -> PyResult<f64> {
        let kind = parse_kind(kind, "kind")?;
        py.detach(|| self.view().early_exercise_premium(kind, strike.0))
            .map_err(python_error)
    }

    /// Annualized Black-76 volatility as a decimal, or None if unavailable.
    fn iv(&self, strike: Number) -> PyResult<Option<f64>> {
        self.view().iv(strike.0).map_err(python_error)
    }

    /// European-equivalent IV for a positive strike. At low time value, it blends
    /// toward a flat wing IV adjusted to the fitted smile where possible.
    fn iv_smoothed(&self, strike: Number) -> PyResult<f64> {
        self.view().iv_smoothed(strike.0).map_err(python_error)
    }

    /// Implied variance to expiry, or None if IV is unavailable.
    fn total_variance(&self, strike: Number) -> PyResult<Option<f64>> {
        self.view().total_variance(strike.0).map_err(python_error)
    }

    /// Resolve a signed Black delta to a smile point, or None if strict IV is unavailable.
    #[pyo3(signature = (kind, delta, *, basis="forward"))]
    fn smile_at_delta(
        &self,
        kind: &str,
        delta: Number,
        basis: &str,
    ) -> PyResult<Option<DeltaPoint>> {
        let kind = parse_kind(kind, "kind")?;
        self.view()
            .smile_at_delta_with(kind, delta.0, delta_basis(basis)?)
            .map(|value| value.map(DeltaPoint::from))
            .map_err(python_error)
    }

    /// Return the strike at a signed Black delta, or None if strict IV is unavailable.
    #[pyo3(signature = (kind, delta, *, basis="forward"))]
    fn strike_for_delta(&self, kind: &str, delta: Number, basis: &str) -> PyResult<Option<f64>> {
        let kind = parse_kind(kind, "kind")?;
        self.view()
            .strike_for_delta_with(kind, delta.0, delta_basis(basis)?)
            .map_err(python_error)
    }

    /// Return strict annualized IV at a signed Black delta, or None if unavailable.
    #[pyo3(signature = (kind, delta, *, basis="forward"))]
    fn iv_at_delta(&self, kind: &str, delta: Number, basis: &str) -> PyResult<Option<f64>> {
        let kind = parse_kind(kind, "kind")?;
        self.view()
            .iv_at_delta_with(kind, delta.0, delta_basis(basis)?)
            .map_err(python_error)
    }

    /// Return fixed-volatility Black Greeks, or None if strict IV is unavailable.
    #[pyo3(signature = (kind, strike, *, basis="forward"))]
    fn black_greeks(
        &self,
        kind: &str,
        strike: Number,
        basis: &str,
    ) -> PyResult<Option<BlackGreeks>> {
        let kind = parse_kind(kind, "kind")?;
        self.view()
            .black_greeks_with(kind, strike.0, delta_basis(basis)?)
            .map(|value| value.map(BlackGreeks::from))
            .map_err(python_error)
    }

    /// Return sticky-moneyness delta and gamma without requiring IV.
    #[pyo3(signature = (kind, strike, *, basis="forward"))]
    fn surface_greeks(&self, kind: &str, strike: Number, basis: &str) -> PyResult<SurfaceGreeks> {
        let kind = parse_kind(kind, "kind")?;
        self.view()
            .surface_greeks_with(kind, strike.0, delta_basis(basis)?)
            .map(SurfaceGreeks::from)
            .map_err(python_error)
    }

    /// Return the first and second strike derivatives of european_price in premium units.
    fn dual_greeks(&self, kind: &str, strike: Number) -> PyResult<DualGreeks> {
        let kind = parse_kind(kind, "kind")?;
        self.view()
            .dual_greeks(kind, strike.0)
            .map(DualGreeks::from)
            .map_err(python_error)
    }

    /// Return annualized model-free implied variance and any quoted-span breakdown.
    fn model_free_variance(&self) -> PyResult<ModelFreeVariance> {
        self.view()
            .model_free_variance()
            .map(ModelFreeVariance::from)
            .map_err(python_error)
    }

    /// Return the annualized variance contribution between optional nonnegative strikes.
    #[pyo3(signature = (low=None, high=None))]
    fn model_free_variance_in(&self, low: Option<Number>, high: Option<Number>) -> PyResult<f64> {
        let bounds = unfold_bindings::strike_bounds(low.map(|v| v.0), high.map(|v| v.0));
        self.view()
            .model_free_variance_in(bounds)
            .map_err(python_error)
    }

    /// Evaluate positive strikes in order. By default return strike, call, put,
    /// iv and density. The basis applies only to Black and sticky-moneyness Greeks.
    #[pyo3(signature = (strikes, *, fields=None, basis="forward"))]
    fn evaluate<'py>(
        &self,
        strikes: &Bound<'py, PyAny>,
        fields: Option<&Bound<'py, PyAny>>,
        basis: &str,
    ) -> PyResult<Bound<'py, PyDict>> {
        evaluate_columns(
            &self.cell.borrow_owner().0,
            self.index,
            strikes,
            fields,
            basis,
        )
    }

    /// Risk-neutral distribution in terminal price units.
    #[getter]
    fn distribution(&self) -> Distribution {
        Distribution::new(Source::Fitted(self.clone()))
    }
}

fn carry_point(py: Python<'_>, point: unfold_core::CarryPoint) -> PyResult<Bound<'_, PyAny>> {
    let fields = pythonize(py, &CarryPoint::from(point))?.cast_into::<PyDict>()?;
    py.import("unfold_py._reports")?
        .getattr("CarryPoint")?
        .call((), Some(&fields))
}

self_cell!(
    struct ExpiryCell {
        owner: Surface,
        #[covariant]
        dependent: CoreExpiry,
    }
);

/// An immutable European expiry with interpolated carry and distribution.
#[pyclass(frozen, module = "unfold_py")]
#[derive(Clone)]
pub(crate) struct InterpolatedExpiry(Arc<ExpiryCell>);

impl InterpolatedExpiry {
    pub(crate) fn view(&self) -> &CoreExpiry<'_> {
        self.0.borrow_dependent()
    }
}

#[pymethods]
impl InterpolatedExpiry {
    #[getter]
    fn carry<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        carry_point(py, self.view().carry())
    }

    #[getter]
    fn delivery(&self) -> Option<&str> {
        self.view().delivery()
    }

    #[getter]
    fn maturity(&self) -> f64 {
        self.view().maturity()
    }

    #[getter]
    fn forward(&self) -> f64 {
        self.view().forward()
    }

    #[getter]
    fn discount_factor(&self) -> Option<f64> {
        self.view().discount_factor()
    }

    #[getter]
    fn prepaid_forward(&self) -> Option<f64> {
        self.view().prepaid_forward()
    }

    #[getter]
    fn zero_rate(&self) -> Option<f64> {
        self.view().zero_rate()
    }

    #[getter]
    fn implied_yield(&self) -> Option<f64> {
        self.view().implied_yield()
    }

    /// Annualized implied volatility at the forward as a decimal, or None.
    #[getter]
    fn atm_iv(&self) -> PyResult<Option<f64>> {
        self.view().atm_iv().map_err(python_error)
    }

    /// Total implied variance at the forward, or None if strict IV is unavailable.
    #[getter]
    fn atm_total_variance(&self) -> PyResult<Option<f64>> {
        self.view().atm_total_variance().map_err(python_error)
    }

    fn european_price(&self, kind: &str, strike: Number) -> PyResult<f64> {
        self.view()
            .european_price(parse_kind(kind, "kind")?, strike.0)
            .map_err(python_error)
    }

    fn iv(&self, strike: Number) -> PyResult<Option<f64>> {
        self.view().iv(strike.0).map_err(python_error)
    }

    /// Implied variance to expiry, or None if IV is unavailable.
    fn total_variance(&self, strike: Number) -> PyResult<Option<f64>> {
        self.view().total_variance(strike.0).map_err(python_error)
    }

    /// Resolve a signed Black delta to a smile point, or None if strict IV is unavailable.
    #[pyo3(signature = (kind, delta, *, basis="forward"))]
    fn smile_at_delta(
        &self,
        kind: &str,
        delta: Number,
        basis: &str,
    ) -> PyResult<Option<DeltaPoint>> {
        let kind = parse_kind(kind, "kind")?;
        self.view()
            .smile_at_delta_with(kind, delta.0, delta_basis(basis)?)
            .map(|value| value.map(DeltaPoint::from))
            .map_err(python_error)
    }

    /// Return the strike at a signed Black delta, or None if strict IV is unavailable.
    #[pyo3(signature = (kind, delta, *, basis="forward"))]
    fn strike_for_delta(&self, kind: &str, delta: Number, basis: &str) -> PyResult<Option<f64>> {
        let kind = parse_kind(kind, "kind")?;
        self.view()
            .strike_for_delta_with(kind, delta.0, delta_basis(basis)?)
            .map_err(python_error)
    }

    /// Return strict annualized IV at a signed Black delta, or None if unavailable.
    #[pyo3(signature = (kind, delta, *, basis="forward"))]
    fn iv_at_delta(&self, kind: &str, delta: Number, basis: &str) -> PyResult<Option<f64>> {
        let kind = parse_kind(kind, "kind")?;
        self.view()
            .iv_at_delta_with(kind, delta.0, delta_basis(basis)?)
            .map_err(python_error)
    }

    /// Return fixed-volatility Black Greeks, or None if strict IV is unavailable.
    #[pyo3(signature = (kind, strike, *, basis="forward"))]
    fn black_greeks(
        &self,
        kind: &str,
        strike: Number,
        basis: &str,
    ) -> PyResult<Option<BlackGreeks>> {
        let kind = parse_kind(kind, "kind")?;
        self.view()
            .black_greeks_with(kind, strike.0, delta_basis(basis)?)
            .map(|value| value.map(BlackGreeks::from))
            .map_err(python_error)
    }

    /// Return sticky-moneyness delta and gamma without requiring IV.
    #[pyo3(signature = (kind, strike, *, basis="forward"))]
    fn surface_greeks(&self, kind: &str, strike: Number, basis: &str) -> PyResult<SurfaceGreeks> {
        let kind = parse_kind(kind, "kind")?;
        self.view()
            .surface_greeks_with(kind, strike.0, delta_basis(basis)?)
            .map(SurfaceGreeks::from)
            .map_err(python_error)
    }

    /// Return the first and second strike derivatives of european_price in premium units.
    fn dual_greeks(&self, kind: &str, strike: Number) -> PyResult<DualGreeks> {
        let kind = parse_kind(kind, "kind")?;
        self.view()
            .dual_greeks(kind, strike.0)
            .map(DualGreeks::from)
            .map_err(python_error)
    }

    /// Return annualized model-free implied variance and any quoted-span breakdown.
    fn model_free_variance(&self) -> PyResult<ModelFreeVariance> {
        self.view()
            .model_free_variance()
            .map(ModelFreeVariance::from)
            .map_err(python_error)
    }

    /// Return the annualized variance contribution between optional nonnegative strikes.
    #[pyo3(signature = (low=None, high=None))]
    fn model_free_variance_in(&self, low: Option<Number>, high: Option<Number>) -> PyResult<f64> {
        let bounds = unfold_bindings::strike_bounds(low.map(|v| v.0), high.map(|v| v.0));
        self.view()
            .model_free_variance_in(bounds)
            .map_err(python_error)
    }

    /// Risk-neutral distribution in terminal price units.
    #[getter]
    fn distribution(&self) -> Distribution {
        Distribution::new(Source::Interpolated(self.clone()))
    }
}
