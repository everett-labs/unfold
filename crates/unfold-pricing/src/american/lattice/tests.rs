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

use approx::assert_abs_diff_eq;

use crate::american::grid::FINE;
use crate::american::lattice::exercise;
use crate::american::lattice::refine;

#[test]
fn triangular_smoothing_survives_gap_product_underflow() {
    for scale in [1.0, 1e-200] {
        for sign in [-1.0, 1.0] {
            let mut values = [0.0; 3];
            exercise(&mut values, &[-sign * scale, 0.0, sign * scale]);
            assert_eq!(values[1], scale / 12.0);
        }
        let mut values = [0.0; 3];
        exercise(&mut values, &[0.0, 0.0, scale]);
        assert_eq!(values[1], 0.0);
    }
}

#[test]
fn nonfinite_gaps_and_interpolation_cannot_select_a_finite_bound() {
    let mut values = [1.0; 3];
    exercise(&mut values, &[-1.0, f64::NAN, 1.0]);
    assert!(values[1].is_nan());

    let mut values = [0.0; 3];
    exercise(&mut values, &[f64::NEG_INFINITY, 0.0, 1.0]);
    assert_eq!(values[1], 0.0);

    let mut layer = [1.0; FINE + 1];
    layer[0] = f64::INFINITY;
    refine(&mut layer, 1.03);
    assert!(layer[1].is_nan());
}

#[test]
fn join_reproduces_affine_payoffs_at_every_fine_node() {
    let r = 1.03_f64;
    for slope in [-1.0, 0.0, 1.0] {
        let mut layer = [f64::NAN; FINE + 1];
        let value = |j: f64| 5.0 + slope * r.powf(j);
        for (i, v) in layer[..FINE / 2 + 3].iter_mut().enumerate() {
            *v = value(2.0 * i as f64 - 2.0);
        }
        refine(&mut layer, r);
        for (j, v) in layer.into_iter().enumerate() {
            assert_abs_diff_eq!(v, value(j as f64), epsilon = 1e-13);
        }
    }
}
