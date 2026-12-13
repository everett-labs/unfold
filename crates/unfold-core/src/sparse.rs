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

//! Assemble quadratic objectives and linear constraints in row order.
//! Clarabel takes compressed columns, so sort and merge entries only at the solver boundary.

use clarabel::algebra::CscMatrix;

/// Sparse matrix entries in (row, column, value) order.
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
        // Sorting also fixes the order in which contributions to each entry are summed.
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

/// Append the coefficients and right-hand side together. The number of
/// constraints need not be known before filtering quotes or refining the grid.
pub(crate) struct ConstraintRows {
    matrix: CooBuilder,
    rhs: Vec<f64>,
}

impl ConstraintRows {
    pub fn with_capacity(columns: usize, rows: usize, entries: usize) -> Self {
        Self {
            matrix: CooBuilder::with_capacity(0, columns, entries),
            rhs: Vec::with_capacity(rows),
        }
    }

    pub fn rhs(&self) -> &[f64] {
        &self.rhs
    }

    pub fn push(&mut self, terms: impl IntoIterator<Item = (usize, f64)>, rhs: f64) {
        let row = self.rhs.len();
        self.matrix.nrows += 1;
        for (column, coefficient) in terms {
            self.matrix.push(row, column, coefficient);
        }
        self.rhs.push(rhs);
    }

    /// Calendar cuts can be appended after solving a snapshot of the current rows.
    pub fn matrix(&self) -> CscMatrix<f64> {
        self.matrix.clone().into_csc()
    }

    /// Stack another block of constraints below these rows before converting to CSC.
    pub fn append(&mut self, other: Self) {
        debug_assert_eq!(self.matrix.ncols, other.matrix.ncols);
        let offset = self.matrix.nrows;
        self.matrix.nrows += other.matrix.nrows;
        self.matrix.triplets.extend(
            other
                .matrix
                .triplets
                .into_iter()
                .map(|(row, col, value)| (offset + row, col, value)),
        );
        self.rhs.extend(other.rhs);
    }

    pub fn into_parts(self) -> (CscMatrix<f64>, Vec<f64>) {
        (self.matrix.into_csc(), self.rhs)
    }

    #[cfg(test)]
    pub fn residuals(&self, solution: &[f64]) -> Vec<f64> {
        let mut values: Vec<_> = self.rhs.iter().map(|b| -b).collect();
        for &(row, col, coefficient) in &self.matrix.triplets {
            values[row] += coefficient * solution[col];
        }
        values
    }
}
