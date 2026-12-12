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

//! Fast, panic-free COO -> CSC sparse matrix builder for Clarabel.

use clarabel::algebra::CscMatrix;

/// Accumulates `(row, col, val)` triplets and converts cleanly into Clarabel's sorted,
/// duplicate-merged CSC format (`CscMatrix<f64>`).
#[derive(Debug, Clone)]
pub struct CooBuilder {
    nrows: usize,
    ncols: usize,
    triplets: Vec<(usize, usize, f64)>,
}

impl CooBuilder {
    pub fn with_capacity(nrows: usize, ncols: usize, cap: usize) -> Self {
        Self {
            nrows,
            ncols,
            triplets: Vec::with_capacity(cap),
        }
    }

    #[inline]
    pub fn push(&mut self, row: usize, col: usize, val: f64) {
        if val != 0.0 {
            debug_assert!(row < self.nrows && col < self.ncols);
            self.triplets.push((row, col, val));
        }
    }

    /// Add symmetric quadratic form `weight * (sum_k c_k x_{i_k})^2` directly into upper triangle
    /// of Hessian `P` (`0.5 x^T P x` convention => adds `2 * weight * c_a * c_b` for `i_a <= i_b`).
    pub fn add_quad(&mut self, terms: &[(usize, f64)], weight: f64) {
        if weight == 0.0 {
            return;
        }
        let w2 = 2.0 * weight;
        for &(i, ci) in terms {
            for &(j, cj) in terms {
                if i <= j {
                    let v = w2 * ci * cj;
                    if v != 0.0 {
                        self.triplets.push((i, j, v));
                    }
                }
            }
        }
    }

    /// Convert accumulated triplets into a valid Clarabel `CscMatrix<f64>` (sorted rows per col,
    /// duplicate entries summed).
    pub fn into_csc(mut self) -> CscMatrix<f64> {
        // Sort by (col, row)
        self.triplets
            .sort_unstable_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));

        let mut colptr = vec![0usize; self.ncols + 1];
        let mut rowval: Vec<usize> = Vec::with_capacity(self.triplets.len());
        let mut nzval: Vec<f64> = Vec::with_capacity(self.triplets.len());

        let mut iter = self.triplets.into_iter().peekable();
        for (c, col_start) in colptr.iter_mut().enumerate().take(self.ncols) {
            *col_start = rowval.len();
            while let Some(&(r, col, v)) = iter.peek() {
                if col != c {
                    break;
                }
                iter.next();
                if rowval.len() > *col_start && rowval.last() == Some(&r) {
                    // SAFETY: rowval and nzval grow together and the current column has an entry.
                    *nzval.last_mut().expect("duplicate row has a stored value") += v;
                    continue;
                }
                rowval.push(r);
                nzval.push(v);
            }
        }
        colptr[self.ncols] = rowval.len();

        CscMatrix::new(self.nrows, self.ncols, colptr, rowval, nzval)
    }
}
