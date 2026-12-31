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

//! Synchronous, single-instance bridge. The JS side copies each request into a
//! Rust-owned buffer, then decodes its reply before the next call. No caller
//! supplies a pointer, owns a Rust allocation, or borrows a surface across calls.

#![cfg_attr(
    not(test),
    deny(
        clippy::panic,
        clippy::todo,
        clippy::unimplemented,
        clippy::unwrap_used
    )
)]

mod query;

use std::cell::RefCell;
use std::collections::BTreeMap;

use serde::Deserialize;
use serde::Serialize;
use unfold_bindings::CarryCurve;
use unfold_bindings::CarryPoint;
use unfold_bindings::Config;
use unfold_bindings::Failure;
use unfold_bindings::OwnedCarryQuery;
use unfold_core::AuditReport;
use unfold_core::ContractSpec;
use unfold_core::Diagnostics;
use unfold_core::Expiry;
use unfold_core::OptionChain;
use unfold_core::Surface;
use unfold_core::SurfaceSnapshot;

use crate::query::CachedSurface;
use crate::query::InterpolatedOperation;
use crate::query::Query;

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
enum Request {
    Fit {
        chain: OptionChain,
        #[serde(default)]
        config: Config,
    },
    ToSnapshot,
    FromSnapshot {
        snapshot: SurfaceSnapshot,
    },
    Audit {
        chain: Option<OptionChain>,
        tol: Option<f64>,
        american_tol: Option<f64>,
    },
    ScoreQuotes {
        chain: OptionChain,
        tol_ticks: Option<f64>,
    },
    InterpolateCarry {
        maturity: f64,
        delivery: Option<String>,
        dividends: Option<String>,
    },
    Interpolated {
        maturity: f64,
        delivery: Option<String>,
        dividends: Option<String>,
        op: InterpolatedOperation,
    },
    Query(Query),
    Free,
}

fn invalid(message: impl ToString) -> Failure {
    Failure {
        kind: "InvalidInput".into(),
        message: message.to_string(),
        causes: vec![],
        expiry_indices: vec![],
    }
}

#[derive(Serialize)]
struct FitSummary<'a> {
    surface: SurfaceSummary<'a>,
    diagnostics: &'a Diagnostics,
    audit: &'a Option<AuditReport>,
}

#[derive(Serialize)]
struct SurfaceSummary<'a> {
    id: u32,
    spec: ContractSpec,
    quote_selection: &'static str,
    carry: CarryCurve<'a>,
    expiries: Vec<ExpiryInfo>,
}

#[derive(Serialize)]
struct ExpiryInfo {
    quoted_strike_range: Option<(f64, f64)>,
    atm_iv: Option<f64>,
    atm_total_variance: Option<f64>,
}

impl From<Expiry<'_>> for ExpiryInfo {
    fn from(e: Expiry<'_>) -> Self {
        Self {
            quoted_strike_range: e.quoted_strike_range(),
            atm_iv: e.atm_iv(),
            atm_total_variance: e.atm_total_variance(),
        }
    }
}

fn try_encode(value: impl Serialize) -> Result<Vec<u8>, Failure> {
    rmp_serde::to_vec_named(&value).map_err(invalid)
}

fn encode(value: impl Serialize) -> Vec<u8> {
    // All replies are fixed schemas of MessagePack primitives and collections.
    rmp_serde::to_vec_named(&value).expect("serializable binding response")
}

#[derive(Default)]
struct Runtime {
    buffer: Vec<u8>,
    surfaces: BTreeMap<u32, CachedSurface>,
    last_id: u32,
}

impl Runtime {
    fn register(
        &mut self,
        surface: Surface,
        reply: impl FnOnce(SurfaceSummary<'_>) -> Result<Vec<u8>, Failure>,
    ) -> Result<Vec<u8>, Failure> {
        let id = self
            .last_id
            .checked_add(1)
            .ok_or_else(|| invalid("surface ID exhausted"))?;
        let response = reply(SurfaceSummary {
            id,
            spec: surface.spec(),
            quote_selection: unfold_bindings::quote_selection(&surface),
            carry: surface.carry().into(),
            expiries: surface.expiries().map(ExpiryInfo::from).collect(),
        })?;
        self.last_id = id;
        self.surfaces.insert(id, surface.into());
        Ok(response)
    }

    fn cached_surface(&mut self, id: u32) -> Result<&mut CachedSurface, Failure> {
        self.surfaces
            .get_mut(&id)
            .ok_or_else(|| invalid("invalid fit"))
    }

    fn dispatch(&mut self, id: u32, index: usize) -> Result<Vec<u8>, Failure> {
        let request = rmp_serde::from_slice(&self.buffer).map_err(invalid)?;
        let surface = || {
            self.surfaces
                .get(&id)
                .map(CachedSurface::borrow_owner)
                .ok_or_else(|| invalid("invalid fit"))
        };
        let carry_query = |delivery, dividends: Option<String>| {
            OwnedCarryQuery::new(delivery, dividends.as_deref().unwrap_or("smooth"))
                .map_err(invalid)
        };
        match request {
            Request::Fit { chain, config } => {
                let anchor = (id != 0).then(surface).transpose()?;
                let fit = config.fit(&chain, anchor)?;
                self.register(fit.surface, |surface| {
                    try_encode(FitSummary {
                        surface,
                        diagnostics: &fit.diagnostics,
                        audit: &fit.audit,
                    })
                })
            }
            Request::ToSnapshot => try_encode(surface()?.to_snapshot()),
            Request::FromSnapshot { snapshot } => self
                .register(Surface::from_snapshot(snapshot)?, |summary| {
                    try_encode(summary)
                }),
            Request::Audit {
                chain,
                tol,
                american_tol,
            } => Ok(encode(unfold_core::audit_surface(
                surface()?,
                chain.as_ref(),
                tol.unwrap_or(unfold_bindings::SHAPE_TOL),
                american_tol.unwrap_or(unfold_bindings::AMERICAN_TOL),
            )?)),
            Request::ScoreQuotes { chain, tol_ticks } => Ok(encode(unfold_core::score_quotes(
                surface()?,
                &chain,
                tol_ticks.unwrap_or(unfold_bindings::TOL_TICKS),
            )?)),
            Request::InterpolateCarry {
                maturity,
                delivery,
                dividends,
            } => {
                let query = carry_query(delivery, dividends)?;
                let point = surface()?
                    .carry()
                    .interpolate_with(maturity, query.as_query())?;
                Ok(encode(CarryPoint::from(point)))
            }
            Request::Interpolated {
                maturity,
                delivery,
                dividends,
                op,
            } => self.cached_surface(id)?.query_interpolated(
                maturity,
                carry_query(delivery, dividends)?,
                op,
            ),
            Request::Query(op) => self.cached_surface(id)?.query(index, op),
            Request::Free => {
                self.surfaces.remove(&id);
                Ok(encode(()))
            }
        }
    }
}

thread_local! {
    static RUNTIME: RefCell<Runtime> = RefCell::default();
}

// SAFETY: The three exports below have unique names in this standalone cdylib.
// The address is valid only until the next call that can replace the buffer.
#[unsafe(no_mangle)]
pub extern "C" fn unfold_reserve(len: usize) -> *mut u8 {
    RUNTIME.with_borrow_mut(|runtime| {
        runtime.buffer.resize(len, 0);
        runtime.buffer.as_mut_ptr()
    })
}

/// Return the reply length. Negative lengths identify a serialized Failure.
#[unsafe(no_mangle)]
pub extern "C" fn unfold_execute(id: u32, index: usize) -> isize {
    RUNTIME.with_borrow_mut(|runtime| {
        let (buffer, sign) = match runtime.dispatch(id, index) {
            Ok(reply) => (reply, 1),
            Err(error) => (encode(error), -1),
        };
        runtime.buffer = buffer;
        sign * runtime.buffer.len() as isize
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn unfold_reply() -> *const u8 {
    RUNTIME.with_borrow(|runtime| runtime.buffer.as_ptr())
}
