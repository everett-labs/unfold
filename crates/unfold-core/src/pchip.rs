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

//! Shape-preserving Fritsch-Carlson PCHIP monotone cubic Hermite interpolator.

#[derive(Debug, Clone)]
pub struct Pchip {
    x: Vec<f64>,
    y: Vec<f64>,
    d: Vec<f64>,
}

impl Pchip {
    /// Construct a shape-preserving PCHIP interpolator on strictly increasing knots `x`.
    pub fn new(x: Vec<f64>, y: Vec<f64>) -> Self {
        let n = x.len();
        assert_eq!(n, y.len());
        assert!(n >= 2);

        if n == 2 {
            let slope = (y[1] - y[0]) / (x[1] - x[0]).max(1e-18);
            return Self {
                x,
                y,
                d: vec![slope, slope],
            };
        }

        let mut h = vec![0.0; n - 1];
        let mut delta = vec![0.0; n - 1];
        for i in 0..(n - 1) {
            h[i] = x[i + 1] - x[i];
            delta[i] = (y[i + 1] - y[i]) / h[i].max(1e-18);
        }

        let mut d = vec![0.0; n];
        for k in 1..(n - 1) {
            if delta[k - 1] * delta[k] > 0.0 {
                let w1 = 2.0 * h[k] + h[k - 1];
                let w2 = h[k] + 2.0 * h[k - 1];
                d[k] = (w1 + w2) / (w1 / delta[k - 1] + w2 / delta[k]);
            } else {
                d[k] = 0.0;
            }
        }

        d[0] = edge_slope(h[0], h[1], delta[0], delta[1]);
        d[n - 1] = edge_slope(h[n - 2], h[n - 3], delta[n - 2], delta[n - 3]);

        Self { x, y, d }
    }

    /// Evaluate the PCHIP spline at `xq` (supports smooth cubic extrapolation outside `[x[0],
    /// x[n-1]]`).
    pub fn eval(&self, xq: f64) -> f64 {
        let n = self.x.len();
        let i = if xq <= self.x[0] {
            0
        } else if xq >= self.x[n - 1] {
            n - 2
        } else {
            self.x
                .partition_point(|&v| v <= xq)
                .saturating_sub(1)
                .min(n - 2)
        };
        let hi = self.x[i + 1] - self.x[i];
        let t = (xq - self.x[i]) / hi;
        let t2 = t * t;
        let t3 = t2 * t;
        let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
        let h10 = t3 - 2.0 * t2 + t;
        let h01 = -2.0 * t3 + 3.0 * t2;
        let h11 = t3 - t2;
        h00 * self.y[i] + h10 * hi * self.d[i] + h01 * self.y[i + 1] + h11 * hi * self.d[i + 1]
    }
}

fn edge_slope(h0: f64, h1: f64, m0: f64, m1: f64) -> f64 {
    let mut d = ((2.0 * h0 + h1) * m0 - h0 * m1) / (h0 + h1);
    if d.signum() != m0.signum() {
        d = 0.0;
    } else if m0.signum() != m1.signum() && d.abs() > (3.0 * m0).abs() {
        d = 3.0 * m0;
    }
    d
}
