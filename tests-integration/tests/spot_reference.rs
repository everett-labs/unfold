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

//! American spot fits discard refuted references and keep single-expiry spot fixed.

use tests_integration::assert_audit_passed;
use tests_integration::spot::spot_book;
use unfold_core::Quote;
use unfold_core::unfold;

#[test]
fn refuted_spot_matches_an_absent_reference_in_either_quote_order() -> unfold_core::Result<()> {
    let mut chain = spot_book(&[100, 200, 300], &[(150, 2.)], 0.);
    let baseline = unfold(&chain)?;
    assert_audit_passed(&baseline);
    let expected = baseline.surface.carry();
    assert_eq!(expected.dividends().unwrap().len(), 1);
    for reversed in [false, true] {
        if reversed {
            for expiry in &mut chain.expiries {
                expiry.quotes.reverse();
            }
        }
        for spot in [99., 101.] {
            chain.spot_ref = Some(spot);
            let fit = unfold(&chain)?;
            assert_audit_passed(&fit);
            let carry = fit.surface.carry();
            assert_eq!(carry.spot(), expected.spot());
            assert_eq!(carry.forwards(), expected.forwards());
            assert_eq!(carry.discount_factors(), expected.discount_factors());
            assert_eq!(carry.dividends(), expected.dividends());
        }
    }
    Ok(())
}

#[test]
fn one_bad_ask_preserves_the_spot_reference() -> unfold_core::Result<()> {
    // A payment before the first expiry makes the spot reference informative.
    let mut chain = spot_book(&[100, 200, 300], &[(50, 2.)], 0.);
    chain.expiries[0]
        .quotes
        .push(Quote::call(80., 19.95, 19.96));
    let absent = unfold(&chain)?;
    chain.spot_ref = Some(100.);
    let fit = unfold(&chain)?;
    assert_audit_passed(&fit);
    let anchored = fit.surface.carry().spot().unwrap();
    let unanchored = absent.surface.carry().spot().unwrap();
    assert!(
        (anchored - 100.).abs() < (unanchored - 100.).abs(),
        "anchored spot {anchored}, unanchored spot {unanchored}"
    );
    Ok(())
}

#[test]
fn single_expiry_keeps_a_shifted_spot_fixed() -> unfold_core::Result<()> {
    let mut chain = spot_book(&[100], &[], 0.);
    chain.spot_ref = Some(101.);
    let fit = unfold(&chain)?;
    assert_audit_passed(&fit);
    assert_eq!(fit.surface.carry().spot(), chain.spot_ref);
    Ok(())
}
