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

use unfold_core::Exn;
use unfold_core::Expiry;
use unfold_core::OptionKind;
use unfold_core::UnfoldError;

pub const DEFAULT_FIELDS: [&str; 4] = ["call", "put", "iv", "density"];
pub const EVALUATION_FIELDS: [&str; 7] = [
    "call",
    "put",
    "iv",
    "density",
    "cdf",
    "prob_above",
    "total_variance",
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

/// Return the selected columns in order. The caller owns the strike column.
/// Visit rows first to preserve the index and cause of the earliest failure.
pub fn evaluate(
    e: Expiry<'_>,
    strikes: &[f64],
    fields: &[impl AsRef<str>],
) -> unfold_core::Result<Vec<Vec<Option<f64>>>> {
    validate_fields(fields)?;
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
        for (field, column) in fields.iter().zip(&mut columns) {
            column.push(match field.as_ref() {
                "call" => Some(pricer.price(OptionKind::Call, k).map_err(at_strike)?),
                "put" => Some(pricer.price(OptionKind::Put, k).map_err(at_strike)?),
                "iv" => e.iv(k).map_err(at_strike)?,
                "density" => Some(dist.density(k)),
                "cdf" => Some(dist.cdf(k)),
                "prob_above" => Some(dist.prob_above(k)),
                "total_variance" => e.total_variance(k).map_err(at_strike)?,
                _ => unreachable!("validated evaluation field"),
            });
        }
    }
    Ok(columns)
}

#[cfg(test)]
mod tests {
    use unfold_core::ContractSpec;
    use unfold_core::ExerciseStyle;
    use unfold_core::ExpiryQuotes;
    use unfold_core::OptionChain;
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

    #[test]
    fn grid_domain_does_not_depend_on_selected_columns() {
        let spec = ContractSpec::linear_spot(ExerciseStyle::European);
        let quotes = vec![
            Quote::call(95., 6.77, 6.87),
            Quote::put(95., 1.82, 1.92),
            Quote::call(100., 3.90, 4.00),
            Quote::put(100., 3.90, 4.00),
            Quote::call(105., 1.99, 2.09),
            Quote::put(105., 6.94, 7.04),
        ];
        let chain = OptionChain::new(spec, 0.01, vec![ExpiryQuotes::new(90.0 / 365.0, quotes)]);
        let fit = unfold(&chain).unwrap();
        let e = fit.surface.expiry(0).unwrap();
        let data = evaluate(e, &[102.5, 1., 102.5], &["iv", "call"]).unwrap();
        assert_eq!(
            data[0],
            [
                e.iv(102.5).unwrap(),
                e.iv(1.).unwrap(),
                e.iv(102.5).unwrap()
            ]
        );
        assert_eq!(data[1][0], Some(e.price(OptionKind::Call, 102.5).unwrap()));
        for fields in [&[][..], &["call"], &["density"], &DEFAULT_FIELDS] {
            for k in [-0., -1., f64::NAN, f64::INFINITY, f64::from_bits(1)] {
                let err = evaluate(e, &[100., k, -2.], fields).unwrap_err();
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
}
