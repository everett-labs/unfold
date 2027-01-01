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

//! Assemble quadratic objectives and linear constraints in row order.
//! Clarabel takes compressed columns, so sort and merge entries only at the solver boundary.

use clarabel::algebra::CscMatrix;

/// Sparse matrix entries in (row, column, value) order.
#[derive(Debug, Clone)]
pub(super) struct CooBuilder {
    nrows: usize,
    ncols: usize,
    rows: Vec<usize>,
    cols: Vec<usize>,
    values: Vec<f64>,
}

impl CooBuilder {
    pub(super) fn with_capacity(nrows: usize, ncols: usize, cap: usize) -> Self {
        Self {
            nrows,
            ncols,
            rows: Vec::with_capacity(cap),
            cols: Vec::with_capacity(cap),
            values: Vec::with_capacity(cap),
        }
    }

    #[inline]
    pub(super) fn push(&mut self, row: usize, col: usize, val: f64) {
        if val != 0.0 {
            debug_assert!(row < self.nrows && col < self.ncols);
            self.rows.push(row);
            self.cols.push(col);
            self.values.push(val);
        }
    }

    /// Add symmetric quadratic form `weight * (sum_k c_k x_{i_k})^2` directly into upper triangle
    /// of Hessian `P` (`0.5 x^T P x` convention => adds `2 * weight * c_a * c_b` for `i_a <= i_b`).
    pub(super) fn add_quad(&mut self, terms: &[(usize, f64)], weight: f64) {
        if weight == 0.0 {
            return;
        }
        let w2 = 2.0 * weight;
        for &(i, ci) in terms {
            for &(j, cj) in terms {
                if i <= j {
                    self.push(i, j, w2 * ci * cj);
                }
            }
        }
    }

    fn append_rows(&mut self, other: Self) {
        debug_assert_eq!(self.ncols, other.ncols);
        let offset = self.nrows;
        self.nrows += other.nrows;
        self.rows
            .extend(other.rows.into_iter().map(|row| offset + row));
        self.cols.extend(other.cols);
        self.values.extend(other.values);
    }

    /// Sum duplicate entries, retaining explicit zeros from cancellation.
    pub(super) fn into_csc(self) -> CscMatrix<f64> {
        CscMatrix::new_from_triplets(self.nrows, self.ncols, self.rows, self.cols, self.values)
    }
}

/// Append the coefficients and right-hand side together. The number of
/// constraints need not be known before filtering quotes or refining the grid.
pub(super) struct ConstraintRows {
    matrix: CooBuilder,
    rhs: Vec<f64>,
}

impl ConstraintRows {
    pub(super) fn with_capacity(columns: usize, rows: usize, entries: usize) -> Self {
        Self {
            matrix: CooBuilder::with_capacity(0, columns, entries),
            rhs: Vec::with_capacity(rows),
        }
    }

    pub(super) fn rhs(&self) -> &[f64] {
        &self.rhs
    }

    pub(super) fn push(&mut self, terms: impl IntoIterator<Item = (usize, f64)>, rhs: f64) {
        let row = self.rhs.len();
        self.matrix.nrows += 1;
        for (column, coefficient) in terms {
            self.matrix.push(row, column, coefficient);
        }
        self.rhs.push(rhs);
    }

    /// Stack another block of constraints below these rows before converting to CSC.
    pub(super) fn append(&mut self, other: Self) {
        self.matrix.append_rows(other.matrix);
        self.rhs.extend(other.rhs);
    }

    pub(super) fn into_parts(self) -> (CscMatrix<f64>, Vec<f64>) {
        (self.matrix.into_csc(), self.rhs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quadratic_contributions_merge_and_keep_cancelled_entries() {
        let mut p = CooBuilder::with_capacity(2, 2, 0);
        p.add_quad(&[(1, 2.0), (0, 1.0)], 1.0);
        p.add_quad(&[(0, 1.0), (1, -2.0)], 1.0);
        let p = p.into_csc();

        assert_eq!(p.get_entry((0, 0)), Some(4.0));
        assert_eq!(p.get_entry((1, 1)), Some(16.0));
        assert_eq!(p.get_entry((0, 1)), Some(0.0));
        assert_eq!(p.get_entry((1, 0)), None);
    }

    #[test]
    fn unsorted_triplets_match_dense_sums_in_either_order() {
        let entries = [(2, 3, 5.0), (1, 1, -2.0), (0, 3, 4.0), (2, 3, -1.0)];
        let mut dense = [[0.0; 5]; 3];
        for (row, col, value) in entries {
            dense[row][col] += value;
        }

        let mut reversed = entries;
        reversed.reverse();
        for order in [entries, reversed] {
            let mut matrix = CooBuilder::with_capacity(3, 5, entries.len());
            for (row, col, value) in order {
                matrix.push(row, col, value);
            }
            let matrix = matrix.into_csc();
            matrix.check_format().unwrap();
            for (row, values) in dense.iter().enumerate() {
                for (col, &expected) in values.iter().enumerate() {
                    assert_eq!(matrix.get_entry((row, col)).unwrap_or_default(), expected);
                }
            }
        }
    }

    #[test]
    fn empty_matrices_preserve_dimensions() {
        for (m, n) in [(0, 0), (0, 3), (2, 0), (2, 3)] {
            let matrix = CooBuilder::with_capacity(m, n, 0).into_csc();
            assert_eq!((matrix.m, matrix.n), (m, n));
            assert_eq!(matrix.colptr, vec![0; n + 1]);
        }
    }
}
