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

use std::cell::Cell;

use unfold_core::DeltaBasis;
use unfold_core::Exn;
use unfold_core::Expiry;
use unfold_core::OptionKind;
use unfold_core::OptionKind::Call;
use unfold_core::OptionKind::Put;
use unfold_core::Surface;
use unfold_core::UnfoldError;

pub const DEFAULT_FIELDS: [&str; 4] = ["call", "put", "iv", "density"];

pub const EVALUATION_FIELDS: [&str; 23] = [
    "call",
    "put",
    "iv",
    "density",
    "cdf",
    "prob_above",
    "total_variance",
    "black_call_delta",
    "black_put_delta",
    "black_gamma",
    "black_vega",
    "black_call_theta",
    "black_put_theta",
    "black_vanna",
    "black_volga",
    "black_call_premium_adjusted_delta",
    "black_put_premium_adjusted_delta",
    "sticky_moneyness_call_delta",
    "sticky_moneyness_put_delta",
    "sticky_moneyness_gamma",
    "dual_call_delta",
    "dual_put_delta",
    "dual_gamma",
];

/// Check the selection before consuming strikes, including for empty grids.
pub fn validate_fields(fields: &[impl AsRef<str>]) -> unfold_core::Result<()> {
    for (i, field) in fields.iter().enumerate() {
        let name = field.as_ref();
        let problem = if !EVALUATION_FIELDS.contains(&name) {
            format!("fields[{i}] must name a selectable column")
        } else if fields[..i].iter().any(|f| f.as_ref() == name) {
            format!("fields[{i}] repeats '{name}'")
        } else {
            continue;
        };
        return Err(Exn::new(UnfoldError::invalid_input(problem)));
    }
    Ok(())
}

/// Check the same carry requirements as the scalar Greeks without probing a strike.
pub fn validate_evaluation(
    surface: &Surface,
    index: usize,
    fields: &[impl AsRef<str>],
    basis: DeltaBasis,
) -> unfold_core::Result<()> {
    validate_fields(fields)?;
    let e = expiry(surface, index)?;
    if !fields.iter().any(|field| {
        let name = field.as_ref();
        name.starts_with("black_") || name.starts_with("sticky_moneyness_")
    }) {
        return Ok(());
    }

    let spec = surface.spec();
    let positive = |v: f64| v.is_finite() && v > 0.;
    let upfront =
        || e.discount_factor().is_some_and(positive) && e.zero_rate().is_some_and(f64::is_finite);
    let supported = match basis {
        DeltaBasis::Forward => true,
        DeltaBasis::DiscountedForward => {
            !spec.is_inverse() && (spec.is_futures_style_margin() || upfront())
        }
        DeltaBasis::Spot => {
            !spec.is_inverse()
                && !spec.is_futures()
                && upfront()
                && e.implied_yield().is_some_and(f64::is_finite)
                && surface
                    .carry()
                    .spot()
                    .zip(e.prepaid_forward())
                    .is_some_and(|(s, a)| positive(s) && a.is_finite() && positive(a / s))
        }
    };
    if !supported {
        return Err(Exn::new(UnfoldError::invalid_input(
            "unsupported delta basis",
        )));
    }
    Ok(())
}

/// Return the selected columns in order. The caller owns the strike column.
/// Visit rows first to preserve the index and cause of the earliest failure.
pub fn evaluate(
    surface: &Surface,
    index: usize,
    strikes: &[f64],
    fields: &[impl AsRef<str>],
    basis: DeltaBasis,
) -> unfold_core::Result<Vec<Vec<Option<f64>>>> {
    validate_evaluation(surface, index, fields, basis)?;
    let e = expiry(surface, index)?;
    let pricer = e.pricer();
    let dist = e.distribution();
    let mut columns: Vec<_> = fields
        .iter()
        .map(|_| Vec::with_capacity(strikes.len()))
        .collect();
    for (i, &k) in strikes.iter().enumerate() {
        let at_strike = |err: Exn<UnfoldError>| {
            let kind = err.kind();
            err.raise(UnfoldError::new(kind, format!("strikes[{i}] (strike {k})")))
        };
        // The grid has the IV domain even for a price-only or empty selection.
        // Ask the core for the precise error without inverting valid prices.
        let ratio = k / e.forward();
        if !(k.is_finite() && k > 0.0 && ratio.is_finite() && ratio > 0.0) {
            e.iv(k).map_err(at_strike)?;
        }
        // Both Black sides share the same strict IV, including its absence.
        let iv = Cell::new(None);
        let mut black = RowCache::new(|kind| {
            if iv.get() == Some(None) {
                return Ok(None);
            }
            let greeks = e.black_greeks_with(kind, k, basis)?;
            iv.set(Some(greeks.map(|g| g.iv)));
            Ok(greeks)
        });
        let mut sticky = RowCache::new(|kind| e.surface_greeks_with(kind, k, basis));
        let mut dual = RowCache::new(|kind| e.dual_greeks(kind, k));
        let mut value = |field: &str| -> unfold_core::Result<Option<f64>> {
            Ok(match field {
                "call" => Some(pricer.price(Call, k)?),
                "put" => Some(pricer.price(Put, k)?),
                "iv" => {
                    if let Some(vol) = iv.get() {
                        vol
                    } else {
                        let vol = e.iv(k)?;
                        iv.set(Some(vol));
                        vol
                    }
                }
                "total_variance" => e.total_variance(k)?,
                "density" => Some(dist.density(k)),
                "cdf" => Some(dist.cdf(k)),
                "prob_above" => Some(dist.prob_above(k)),
                "black_call_delta" => black.get(Call)?.map(|g| g.delta),
                "black_put_delta" => black.get(Put)?.map(|g| g.delta),
                "black_gamma" => black.either()?.map(|g| g.gamma),
                "black_vega" => black.either()?.map(|g| g.vega),
                "black_call_theta" => black.get(Call)?.map(|g| g.theta),
                "black_put_theta" => black.get(Put)?.map(|g| g.theta),
                "black_vanna" => black.either()?.map(|g| g.vanna),
                "black_volga" => black.either()?.map(|g| g.volga),
                "black_call_premium_adjusted_delta" => {
                    black.get(Call)?.map(|g| g.premium_adjusted_delta)
                }
                "black_put_premium_adjusted_delta" => {
                    black.get(Put)?.map(|g| g.premium_adjusted_delta)
                }
                "sticky_moneyness_call_delta" => Some(sticky.get(Call)?.sticky_moneyness_delta),
                "sticky_moneyness_put_delta" => Some(sticky.get(Put)?.sticky_moneyness_delta),
                "sticky_moneyness_gamma" => Some(sticky.either()?.sticky_moneyness_gamma),
                "dual_call_delta" => Some(dual.get(Call)?.delta),
                "dual_put_delta" => Some(dual.get(Put)?.delta),
                "dual_gamma" => Some(dual.either()?.gamma),
                _ => unreachable!("validated evaluation field"),
            })
        };
        for (field, column) in fields.iter().zip(&mut columns) {
            column.push(value(field.as_ref()).map_err(at_strike)?);
        }
    }
    Ok(columns)
}

// One per Greek family and strike. For Black, a computed None is a cache hit.
struct RowCache<T, F> {
    call: Option<T>,
    put: Option<T>,
    compute: F,
}

impl<T: Copy, F: Fn(OptionKind) -> unfold_core::Result<T>> RowCache<T, F> {
    fn new(compute: F) -> Self {
        Self {
            call: None,
            put: None,
            compute,
        }
    }

    fn get(&mut self, kind: OptionKind) -> unfold_core::Result<T> {
        let slot = match kind {
            Call => &mut self.call,
            Put => &mut self.put,
        };
        if let Some(value) = *slot {
            return Ok(value);
        }
        let value = (self.compute)(kind)?;
        *slot = Some(value);
        Ok(value)
    }

    fn cached(&self) -> Option<T> {
        self.call.or(self.put)
    }

    fn either(&mut self) -> unfold_core::Result<T> {
        self.cached().map_or_else(|| self.get(Call), Ok)
    }
}

fn expiry(surface: &Surface, index: usize) -> unfold_core::Result<Expiry<'_>> {
    surface
        .expiry(index)
        .ok_or_else(|| Exn::new(UnfoldError::invalid_input("invalid expiry")))
}

#[cfg(test)]
mod tests {
    use serde_json::from_value;
    use serde_json::json;
    use serde_json::to_value;
    use unfold_core::ContractSpec;
    use unfold_core::DeltaBasis::DiscountedForward;
    use unfold_core::DeltaBasis::Forward;
    use unfold_core::DeltaBasis::Spot;
    use unfold_core::ExerciseStyle::European;
    use unfold_core::ExpiryQuotes;
    use unfold_core::OptionChain;
    use unfold_core::PremiumStyle;
    use unfold_core::Quote;
    use unfold_core::unfold;

    use super::*;
    use crate::Failure;

    #[test]
    fn field_errors_identify_the_first_invalid_selection() {
        validate_fields(&DEFAULT_FIELDS).unwrap();
        validate_fields(&EVALUATION_FIELDS).unwrap();
        for (fields, reason) in [
            (["iv", "iv", "other"], "fields[1] repeats 'iv'"),
            (
                ["strike", "put", "put"],
                "fields[0] must name a selectable column",
            ),
        ] {
            let error = validate_fields(&fields).unwrap_err();
            assert_eq!(error.message(), reason);
        }
    }

    fn surface(spec: ContractSpec) -> Surface {
        let mut quotes = vec![
            Quote::call(95., 6.77, 6.87),
            Quote::put(95., 1.82, 1.92),
            Quote::call(100., 3.90, 4.00),
            Quote::put(100., 3.90, 4.00),
            Quote::call(105., 1.99, 2.09),
            Quote::put(105., 6.94, 7.04),
        ];
        let unit = if spec.is_inverse() { 0.01 } else { 1. };
        for quote in &mut quotes {
            quote.bid = quote.bid.map(|v| v * unit);
            quote.ask = quote.ask.map(|v| v * unit);
        }
        let expiry = ExpiryQuotes::new(90.0 / 365.0, quotes);
        let chain = OptionChain::new(spec, 0.01 * unit, vec![expiry]);
        unfold(&chain).unwrap().surface
    }

    #[test]
    fn grid_domain_does_not_depend_on_selected_columns() {
        let surface = surface(ContractSpec::linear_spot(European));
        let e = surface.expiry(0).unwrap();
        let data = evaluate(&surface, 0, &[102.5, 1., 102.5], &["iv", "call"], Forward).unwrap();
        assert_eq!(
            data[0],
            [
                e.iv(102.5).unwrap(),
                e.iv(1.).unwrap(),
                e.iv(102.5).unwrap()
            ]
        );
        assert_eq!(data[1][0], Some(e.price(Call, 102.5).unwrap()));
        for fields in [&[][..], &["call"], &["density"], &DEFAULT_FIELDS] {
            for k in [-0., -1., f64::NAN, f64::INFINITY, f64::from_bits(1)] {
                let err = evaluate(&surface, 0, &[100., k, -2.], fields, Forward).unwrap_err();
                let scalar = e.iv(k).unwrap_err();
                assert_eq!(err.kind(), scalar.kind());
                assert_eq!(err.message(), format!("strikes[1] (strike {k})"));
                assert_eq!(
                    Failure::from(err).causes,
                    [scalar.frame().error().to_string()]
                );
            }
        }
    }

    #[test]
    fn selected_columns_match_scalars_in_any_order() -> unfold_core::Result<()> {
        let linear = surface(ContractSpec::linear_spot(European));
        let inverse = surface(ContractSpec::inverse_spot());
        let margin = surface(ContractSpec::linear_futures(
            European,
            PremiumStyle::FuturesStyle,
        ));
        for (s, basis) in [
            (&linear, Forward),
            (&linear, DiscountedForward),
            (&linear, Spot),
            (&inverse, Forward),
            (&margin, DiscountedForward),
        ] {
            let e = s.expiry(0).unwrap();
            let d = e.distribution();
            let k = 102.5;
            let c = e.black_greeks_with(Call, k, basis)?.unwrap();
            let p = e.black_greeks_with(Put, k, basis)?.unwrap();
            let sc = e.surface_greeks_with(Call, k, basis)?;
            let sp = e.surface_greeks_with(Put, k, basis)?;
            let dc = e.dual_greeks(Call, k)?;
            let dp = e.dual_greeks(Put, k)?;
            // Put first exercises shared sensitivities without populating Call.
            let mut expected = [
                ("call", Some(e.price(Call, k)?)),
                ("put", Some(e.price(Put, k)?)),
                ("iv", e.iv(k)?),
                ("density", Some(d.density(k))),
                ("cdf", Some(d.cdf(k))),
                ("prob_above", Some(d.prob_above(k))),
                ("total_variance", e.total_variance(k)?),
                ("black_put_delta", Some(p.delta)),
                ("black_gamma", Some(c.gamma)),
                ("black_vega", Some(c.vega)),
                ("black_vanna", Some(c.vanna)),
                ("black_volga", Some(c.volga)),
                ("black_call_delta", Some(c.delta)),
                ("black_call_theta", Some(c.theta)),
                ("black_put_theta", Some(p.theta)),
                (
                    "black_call_premium_adjusted_delta",
                    Some(c.premium_adjusted_delta),
                ),
                (
                    "black_put_premium_adjusted_delta",
                    Some(p.premium_adjusted_delta),
                ),
                (
                    "sticky_moneyness_put_delta",
                    Some(sp.sticky_moneyness_delta),
                ),
                ("sticky_moneyness_gamma", Some(sc.sticky_moneyness_gamma)),
                (
                    "sticky_moneyness_call_delta",
                    Some(sc.sticky_moneyness_delta),
                ),
                ("dual_put_delta", Some(dp.delta)),
                ("dual_gamma", Some(dc.gamma)),
                ("dual_call_delta", Some(dc.delta)),
            ];
            for _ in 0..2 {
                let fields = expected.map(|(field, _)| field);
                let grid = evaluate(s, 0, &[k], &fields, basis)?;
                for ((name, value), column) in expected.into_iter().zip(grid) {
                    assert_eq!(
                        column[0].map(f64::to_bits),
                        value.map(f64::to_bits),
                        "{name} {basis:?}"
                    );
                }
                expected.reverse();
            }
        }
        Ok(())
    }

    #[test]
    fn total_variance_stays_finite_when_annual_variance_overflows() -> unfold_core::Result<()> {
        // A small forward keeps Black theta representable at this maturity.
        let quotes = vec![
            Quote::call(0.4, 0.225, 0.227),
            Quote::put(0.4, 0.125, 0.127),
            Quote::call(0.5, 0.190, 0.192),
            Quote::put(0.5, 0.190, 0.192),
            Quote::call(0.6, 0.163, 0.165),
            Quote::put(0.6, 0.263, 0.265),
        ];
        let expiry = ExpiryQuotes::new(1e-9, quotes);
        let chain = OptionChain::new(ContractSpec::linear_spot(European), 0.001, vec![expiry]);
        let fitted = unfold(&chain)?.surface;
        let mut payload = to_value(fitted.to_snapshot()).unwrap();
        let row = &mut payload["expiries"][0];
        let forward = row["forward"].clone();
        row["maturity"] = json!(1e-309);
        row["discount_factor"] = json!(1.0);
        row["prepaid_forward"] = forward.clone();
        payload["spot"] = forward;
        let surface = Surface::from_snapshot(from_value(payload).unwrap())?;
        let e = surface.expiry(0).unwrap();
        let k = 0.5;
        let iv = e.iv(k)?.unwrap();
        let variance = e.total_variance(k)?.unwrap();
        assert!(iv.is_finite() && (iv * iv).is_infinite(), "iv={iv}");
        assert!(variance.is_finite() && variance > 0., "variance={variance}");

        let grid = evaluate(&surface, 0, &[k], &["iv", "total_variance"], Forward)?;
        assert_eq!(grid[0], [Some(iv)]);
        assert_eq!(grid[1], [Some(variance)]);
        for fields in [
            &["total_variance"][..],
            &["black_call_delta", "total_variance"],
        ] {
            let grid = evaluate(&surface, 0, &[k], fields, Forward)?;
            assert_eq!(grid.last().unwrap(), &[Some(variance)], "{fields:?}");
        }
        Ok(())
    }

    #[test]
    fn missing_iv_only_nulls_volatility_and_black_columns() -> unfold_core::Result<()> {
        let linear = surface(ContractSpec::linear_spot(European));
        let k = 1e100;
        assert_eq!(linear.expiry(0).unwrap().iv(k)?, None);
        let grid = evaluate(&linear, 0, &[k], &EVALUATION_FIELDS, Spot)?;
        for (field, column) in EVALUATION_FIELDS.into_iter().zip(grid) {
            if matches!(field, "iv" | "total_variance") || field.starts_with("black_") {
                assert_eq!(column, [None], "{field}");
            } else {
                assert!(column[0].is_some_and(f64::is_finite), "{field} {column:?}");
            }
        }
        Ok(())
    }

    #[test]
    fn preflight_checks_expiry_even_for_basis_independent_fields() {
        let linear = surface(ContractSpec::linear_spot(European));
        for fields in [&[][..], &DEFAULT_FIELDS, &["dual_gamma"]] {
            validate_evaluation(&linear, 0, fields, Forward).unwrap();
            validate_evaluation(&linear, 1, fields, Forward).unwrap_err();
        }
    }

    #[test]
    fn empty_grids_require_basis_support_only_for_black_and_surface() -> unfold_core::Result<()> {
        let inverse = surface(ContractSpec::inverse_spot());
        let futures = surface(ContractSpec::linear_futures(
            European,
            PremiumStyle::Upfront,
        ));
        for (s, basis) in [
            (&inverse, Spot),
            (&inverse, DiscountedForward),
            (&futures, Spot),
        ] {
            for field in ["black_gamma", "sticky_moneyness_put_delta"] {
                let err = evaluate(s, 0, &[], &["iv", field], basis).unwrap_err();
                assert_eq!(err.message(), "unsupported delta basis");
            }
            for fields in [&[][..], &DEFAULT_FIELDS, &["cdf", "dual_gamma"]] {
                evaluate(s, 0, &[], fields, basis)?;
            }
        }
        Ok(())
    }
}
