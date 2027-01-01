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

//! Convert named Python records to the core types. Never pass numbers through
//! JSON: None, NaN and signed zero have distinct meanings.

use pyo3::exceptions::PyTypeError;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBool;
use pyo3::types::PyByteArray;
use pyo3::types::PyBytes;
use pyo3::types::PyDict;
use pyo3::types::PyFloat;
use pyo3::types::PyInt;
use pyo3::types::PyIterator;
use pyo3::types::PyList;
use pyo3::types::PyMapping;
use pyo3::types::PyString;
use pyo3::types::PyTuple;
use unfold_bindings::OwnedCarryQuery;
use unfold_core::DeclaredDividend;
use unfold_core::ExpiryQuotes;
use unfold_core::OptionChain;
use unfold_core::OptionKind;
use unfold_core::Quote;
use unfold_core::RatePoint;

use crate::error::invalid;

/// Exclude booleans and arrays before using Python's float or index protocol.
pub(crate) struct Number<T = f64>(pub(crate) T);

impl<'a, 'py, T: FromPyObject<'a, 'py>> FromPyObject<'a, 'py> for Number<T> {
    type Error = PyErr;

    fn extract(value: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        check_scalar(&value)?;
        T::extract(value).map(Self).map_err(Into::into)
    }
}

pub(crate) fn rows<'py>(input: &Bound<'py, PyAny>, name: &str) -> PyResult<Bound<'py, PyIterator>> {
    // In particular, empty strings and mappings must not look like empty lists.
    if input.is_instance_of::<PyString>()
        || input.is_instance_of::<PyBytes>()
        || input.is_instance_of::<PyByteArray>()
        || input.is_instance_of::<PyMapping>()
    {
        return Err(PyTypeError::new_err(format!(
            "{name} must be an iterable, not a string, byte string or mapping"
        )));
    }
    input
        .try_iter()
        .map_err(|err| context(input.py(), err, format!("{name} must be iterable")))
}

pub(crate) fn number(value: &Bound<'_, PyAny>, path: &str) -> PyResult<f64> {
    value
        .extract::<Number>()
        .map(|n| n.0)
        .map_err(|err| context(value.py(), err, format!("{path} must be a number")))
}

pub(crate) fn carry_query(delivery: Option<String>, dividends: &str) -> PyResult<OwnedCarryQuery> {
    OwnedCarryQuery::new(delivery, dividends).map_err(|msg| invalid(msg.into()))
}

pub(crate) fn delta_basis(value: &str) -> PyResult<unfold_core::DeltaBasis> {
    unfold_bindings::delta_basis(value).map_err(|msg| invalid(msg.into()))
}

pub(crate) fn kind(value: &str, path: &str) -> PyResult<OptionKind> {
    match value {
        "call" => Ok(OptionKind::Call),
        "put" => Ok(OptionKind::Put),
        _ => Err(invalid(format!("{path} must be 'call' or 'put'"))),
    }
}

pub(crate) fn contract(row: &Bound<'_, PyAny>, i: usize) -> PyResult<(OptionKind, f64)> {
    let (name, Number(strike)) = row.extract::<(String, Number)>().map_err(|err| {
        context(
            row.py(),
            err,
            format!("contracts[{i}] must be a (kind, strike) tuple"),
        )
    })?;
    Ok((kind(&name, &format!("contracts[{i}] kind"))?, strike))
}

struct Record<'a, 'py> {
    data: &'a Bound<'py, PyDict>,
    path: &'a str,
}

impl<'a, 'py> Record<'a, 'py> {
    fn new(record: &'a Bound<'py, PyAny>, path: &'a str, keys: &[&str]) -> PyResult<Self> {
        let data = record
            .cast::<PyDict>()
            .map_err(|_| PyTypeError::new_err(format!("{path} must be a dictionary")))?;
        for key in data.keys() {
            let key = key.extract::<String>()?;
            if !keys.contains(&key.as_str()) {
                return Err(invalid(format!("{path}: unknown field `{key}`")));
            }
        }
        Ok(Self { data, path })
    }

    fn required(&self, key: &str) -> PyResult<Bound<'py, PyAny>> {
        self.data
            .get_item(key)?
            .ok_or_else(|| PyTypeError::new_err(format!("{}.{} is required", self.path, key)))
    }

    fn number(&self, key: &str) -> PyResult<f64> {
        number(&self.required(key)?, &format!("{}.{}", self.path, key))
    }

    fn optional_number(&self, key: &str) -> PyResult<Option<f64>> {
        self.data
            .get_item(key)?
            .filter(|v| !v.is_none())
            .map(|v| number(&v, &format!("{}.{}", self.path, key)))
            .transpose()
    }

    fn optional_string(&self, key: &str) -> PyResult<Option<String>> {
        self.data
            .get_item(key)?
            .filter(|v| !v.is_none())
            .map(|v| {
                v.extract().map_err(|err| {
                    context(v.py(), err, format!("{}.{key} must be a string", self.path))
                })
            })
            .transpose()
    }
}

pub(crate) fn chain(input: &Bound<'_, PyAny>) -> PyResult<OptionChain> {
    let c = Record::new(
        input,
        "chain",
        &[
            "spec",
            "tick",
            "spot_ref",
            "label",
            "rate_curve",
            "declared_dividends",
            "expiries",
        ],
    )?;
    let spec = c.required("spec")?;
    let fields = spec
        .cast::<PyDict>()
        .map_err(|_| PyTypeError::new_err("spec must be a dictionary"))?;
    // Serde also accepts externally tagged enum maps. Only expose string names.
    for (key, value) in fields.iter() {
        if !value.is_instance_of::<PyString>() {
            return Err(PyTypeError::new_err(format!("spec.{key} must be a string")));
        }
    }
    Ok(OptionChain {
        // Let ContractSpec deserialize the enums, apply the default premium
        // style and reject unsupported combinations exactly as in Rust.
        spec: pythonize::depythonize(&spec).map_err(|err| invalid(err.to_string()))?,
        tick: c.number("tick")?,
        spot_ref: c.optional_number("spot_ref")?,
        label: c.optional_string("label")?,
        rate_curve: c
            .data
            .get_item("rate_curve")?
            .filter(|v| !v.is_none())
            .map(|v| {
                rows(&v, "rate_curve")?
                    .enumerate()
                    .map(|(i, row)| rate_point(&row?, i))
                    .collect::<PyResult<Vec<_>>>()
            })
            .transpose()?
            .unwrap_or_default(),
        declared_dividends: c
            .data
            .get_item("declared_dividends")?
            .filter(|v| !v.is_none())
            .map(|v| {
                rows(&v, "declared_dividends")?
                    .enumerate()
                    .map(|(i, row)| declared_dividend(&row?, i))
                    .collect::<PyResult<Vec<_>>>()
            })
            .transpose()?
            .unwrap_or_default(),
        expiries: rows(&c.required("expiries")?, "expiries")?
            .enumerate()
            .map(|(i, row)| expiry(&row?, i))
            .collect::<PyResult<_>>()?,
    })
}

pub(crate) fn config(value: &Bound<'_, PyDict>) -> PyResult<unfold_bindings::Config> {
    // Pythonize uses truthiness for bool and Python accepts bool as a number.
    for (key, group) in value.iter() {
        match key.extract::<String>()?.as_str() {
            "run_audit" => {
                group.cast::<PyBool>()?;
            }
            "quote_selection" => {
                group.cast::<PyString>()?;
            }
            "carry" | "american" | "spline" => {
                for (field, scalar) in group.cast::<PyDict>()?.iter() {
                    if field.eq("allow_negative_rates")? {
                        scalar.cast::<PyBool>()?;
                    } else {
                        check_scalar(&scalar)?;
                    }
                }
            }
            _ => {}
        }
    }
    pythonize::depythonize(value).map_err(|err| invalid(err.to_string()))
}

pub(crate) fn snapshot(value: &Bound<'_, PyAny>) -> PyResult<unfold_core::SurfaceSnapshot> {
    let record = value.cast_exact::<PyDict>()?;
    snapshot_record(record, "snapshot")?;
    pythonize::depythonize(record).map_err(|err| invalid(err.to_string()))
}

fn check_scalar(value: &Bound<'_, PyAny>) -> PyResult<()> {
    if value.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err("expected a number, got bool"));
    }
    // Array libraries may silently convert booleans, complex scalars or
    // one-element vectors to f64. Check their scalar metadata without
    // importing an optional array package.
    if !value.is_instance_of::<PyInt>() && !value.is_instance_of::<PyFloat>() {
        if let Some(ndim) = value.getattr_opt("ndim")? {
            if !ndim.eq(0)? {
                return Err(PyTypeError::new_err("expected a scalar, got an array"));
            }
        }
        if let Some(dtype) = value.getattr_opt("dtype")? {
            if let Some(kind) = dtype.getattr_opt("kind")? {
                if !matches!(kind.extract::<String>()?.as_str(), "i" | "u" | "f") {
                    return Err(PyTypeError::new_err("expected a real numeric scalar"));
                }
            }
        }
    }
    Ok(())
}

// Retain Python's own errors on overflow or user-defined failures.
fn context(py: Python<'_>, err: PyErr, detail: String) -> PyErr {
    if !err.is_instance_of::<PyTypeError>(py) && !err.is_instance_of::<PyValueError>(py) {
        return err;
    }
    let wrapper = PyTypeError::new_err(detail);
    wrapper.set_cause(py, Some(err));
    wrapper
}

fn quote(value: &Bound<'_, PyAny>, path: &str) -> PyResult<Quote> {
    let q = Record::new(
        value,
        path,
        &["kind", "strike", "bid", "ask", "tick", "label"],
    )?;
    let name = q
        .required("kind")?
        .extract::<String>()
        .map_err(|err| context(value.py(), err, format!("{path}.kind must be a string")))?;
    Ok(Quote {
        kind: kind(&name, &format!("{path}.kind"))?,
        strike: q.number("strike")?,
        bid: q.optional_number("bid")?,
        ask: q.optional_number("ask")?,
        tick: q.optional_number("tick")?,
        label: q.optional_string("label")?,
    })
}

fn expiry(value: &Bound<'_, PyAny>, i: usize) -> PyResult<ExpiryQuotes> {
    let path = format!("expiries[{i}]");
    let e = Record::new(
        value,
        &path,
        &["maturity", "public_forward", "label", "delivery", "quotes"],
    )?;
    Ok(ExpiryQuotes {
        maturity: e.number("maturity")?,
        delivery: e.optional_string("delivery")?,
        public_forward: e.optional_number("public_forward")?,
        label: e.optional_string("label")?,
        quotes: rows(&e.required("quotes")?, &format!("{path}.quotes"))?
            .enumerate()
            .map(|(j, row)| quote(&row?, &format!("{path}.quotes[{j}]")))
            .collect::<PyResult<_>>()?,
    })
}

fn rate_point(value: &Bound<'_, PyAny>, i: usize) -> PyResult<RatePoint> {
    let path = format!("rate_curve[{i}]");
    let p = Record::new(value, &path, &["maturity", "zero_rate"])?;
    Ok(RatePoint {
        maturity: p.number("maturity")?,
        zero_rate: p.number("zero_rate")?,
    })
}

fn declared_dividend(value: &Bound<'_, PyAny>, i: usize) -> PyResult<DeclaredDividend> {
    let path = format!("declared_dividends[{i}]");
    let d = Record::new(value, &path, &["ex_time", "amount"])?;
    Ok(DeclaredDividend {
        ex_time: d.number("ex_time")?,
        amount: d.optional_number("amount")?,
    })
}

// Schema v1 has no booleans. Check every leaf before Python can coerce bool
// to a number, and require named records even where serde accepts sequences.
fn snapshot_scalar(value: &Bound<'_, PyAny>, field: &str) -> PyResult<()> {
    if value.is_none()
        || value.is_exact_instance_of::<PyString>()
        || value.is_exact_instance_of::<PyFloat>()
        || value.is_exact_instance_of::<PyInt>()
    {
        return Ok(());
    }
    Err(invalid(format!("invalid snapshot scalar in {field}")))
}

// Subclasses can expose different contents to iteration and deserialization.
fn snapshot_array<'py>(value: &Bound<'py, PyAny>, field: &str) -> PyResult<Bound<'py, PyIterator>> {
    if !value.is_exact_instance_of::<PyList>() && !value.is_exact_instance_of::<PyTuple>() {
        return Err(invalid(format!("{field} must be a built-in list or tuple")));
    }
    value.try_iter()
}

fn snapshot_record(record: &Bound<'_, PyDict>, name: &str) -> PyResult<()> {
    for (key, value) in record.iter() {
        if !key.is_exact_instance_of::<PyString>() {
            return Err(invalid(format!("{name} keys must be built-in strings")));
        }
        let key = key
            .extract::<String>()
            .map_err(|err| invalid(err.to_string()))?;
        match (name, key.as_str()) {
            ("snapshot", "spec") | ("expiry", "carry_source") => {
                let nested = value
                    .cast_exact::<PyDict>()
                    .map_err(|_| invalid(format!("{key} must be a built-in dict")))?;
                snapshot_record(nested, &key)?;
            }
            ("snapshot", "expiries") => {
                for row in snapshot_array(&value, &key)? {
                    let row = row?;
                    let expiry = row
                        .cast_exact::<PyDict>()
                        .map_err(|_| invalid("expiry must be a built-in dict".into()))?;
                    snapshot_record(expiry, "expiry")?;
                }
            }
            ("expiry", "controls" | "breakpoints" | "quoted_strike_range") if !value.is_none() => {
                for item in snapshot_array(&value, &key)? {
                    snapshot_scalar(&item?, &key)?;
                }
            }
            _ => snapshot_scalar(&value, &key)?,
        }
    }
    Ok(())
}
