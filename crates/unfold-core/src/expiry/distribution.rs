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

//! Distribution queries for one fitted expiry.

use exn::bail;

use super::Coordinate;
use super::Expiry;
use crate::error::Result;
use crate::error::UnfoldError;
use crate::validation::non_negative;

/// Risk-neutral distribution of the terminal underlying price for one expiry.
///
/// Queries start in price units. Use [`normalized()`](Self::normalized) for
/// forward ratios or [`log_returns()`](Self::log_returns) for their natural logs.
/// Each view uses the same European-equivalent curve, including for American
/// options. Inverse contracts use the quote-currency forward measure under
/// the model's unit coin discount factor.
///
/// Density follows the fitted spline. Probability and quantile queries integrate
/// that density analytically, correcting for small deviations from unit mass due
/// to solver tolerances. The first such query caches both tails at each knot.
///
/// Thresholds may be negative or infinite. A NaN threshold returns
/// [`InvalidInput`](crate::ErrorKind::InvalidInput) in every view.
///
/// ```
/// # fn example(expiry: unfold_core::Expiry<'_>) -> unfold_core::Result<()> {
/// let dist = expiry.distribution();
/// let lower = dist.quantile(0.10)?;
/// let upper = dist.quantile(0.90)?;
/// let within_10_pct = dist.normalized().prob_between(0.9, 1.1)?;
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Copy, Debug)]
pub struct Distribution<'a> {
    expiry: Expiry<'a>,
    coordinate: Coordinate,
}

impl<'a> Distribution<'a> {
    pub(super) fn new(expiry: Expiry<'a>) -> Self {
        Self {
            expiry,
            coordinate: Coordinate::Price,
        }
    }

    /// Use the ratio to the forward, so a strike `K` is queried at `K / F`.
    pub fn normalized(&self) -> Self {
        Self {
            coordinate: Coordinate::Normalized,
            ..*self
        }
    }

    /// Alias for [`normalized()`](Self::normalized). Moneyness here means `K / F`.
    pub fn moneyness(&self) -> Self {
        self.normalized()
    }

    /// Use `ln(K / F)` relative to the forward at this expiry, even from a normalized view.
    pub fn log_returns(&self) -> Self {
        Self {
            coordinate: Coordinate::LogMoneyness,
            ..*self
        }
    }

    fn ratio(&self, value: f64) -> Result<f64> {
        if value.is_nan() {
            bail!(UnfoldError::invalid_input(
                "distribution threshold cannot be NaN"
            ));
        }
        Ok(self.coordinate.ratio(value, self.expiry.forward()))
    }

    /// Fitted probability density per unit of the active coordinate.
    pub fn density(&self, value: f64) -> Result<f64> {
        let x = self.ratio(value)?;
        let surface = self.expiry.surface;
        let density = if let Some(log_mass) = self.extreme_left_log_mass(value, x) {
            // dP/d(ln x) = (alpha - 1) P. Apply the Jacobian and undo the
            // CDF normalization before exponentiating, since P can round to zero.
            let log_slope =
                (surface.left_tail_alpha() - 1.0).ln() + log_mass + self.cumulative().total.ln();
            match self.coordinate {
                Coordinate::LogMoneyness => log_slope.exp(),
                _ => (log_slope - value.ln()).exp(),
            }
        } else if x <= 0.0 || x.is_infinite() {
            return Ok(0.0);
        } else {
            let density = surface.normalized_density(self.expiry.index, x);
            match self.coordinate {
                Coordinate::Price => density / self.expiry.forward(),
                Coordinate::Normalized => density,
                Coordinate::LogMoneyness => density * x,
            }
        };
        non_negative("density", density)?;
        Ok(density)
    }

    /// Probability of finishing at or below `value` in the active coordinate.
    pub fn cdf(&self, value: f64) -> Result<f64> {
        Ok(self.tails(value, self.ratio(value)?).below)
    }

    /// Probability of finishing above `value`, retaining precision in the right tail.
    pub fn prob_above(&self, value: f64) -> Result<f64> {
        Ok(self.tails(value, self.ratio(value)?).above)
    }

    /// Probability of finishing in `(lo, hi]`. Empty or reversed intervals have zero mass.
    pub fn prob_between(&self, lo: f64, hi: f64) -> Result<f64> {
        let x_lo = self.ratio(lo)?;
        let x_hi = self.ratio(hi)?;
        if lo >= hi {
            return Ok(0.0);
        }
        let left = self.tails(lo, x_lo);
        let right = self.tails(hi, x_hi);
        Ok(if left.below > right.above {
            (left.above - right.above).max(0.0)
        } else {
            (right.below - left.below).max(0.0)
        })
    }

    /// Smallest value whose CDF reaches `p`, in the active coordinate.
    ///
    /// # Errors
    ///
    /// Requires `0 < p < 1` and a representable result in the active view.
    /// Use [`Self::log_returns`] for prices too small to represent directly.
    pub fn quantile(&self, p: f64) -> Result<f64> {
        if !(0.0 < p && p < 1.0) {
            bail!(UnfoldError::invalid_input(format!(
                "quantile probability must be strictly between 0 and 1, got {p}"
            )));
        }
        let surface = self.expiry.surface;
        let grid = surface.x_grid();
        let mass = self.cumulative();
        let upper = p > 0.5;
        let target = if upper { 1.0 - p } else { p };
        let i = mass.nodes.partition_point(|node| {
            if upper {
                node.above > target
            } else {
                node.below < target
            }
        });
        let last = grid.len() - 1;
        let x = if i == 0 {
            let power = surface.left_tail_alpha() - 1.0;
            let x = grid[0] * (p / mass.nodes[0].below).powf(1.0 / power);
            if x < f64::MIN_POSITIVE {
                let log_x = grid[0].ln() + (p.ln() - mass.nodes[0].below.ln()) / power;
                match self.coordinate {
                    Coordinate::LogMoneyness => return Ok(log_x),
                    Coordinate::Price => {
                        return checked_quantile((log_x + self.expiry.forward().ln()).exp());
                    }
                    Coordinate::Normalized => return checked_quantile(log_x.exp()),
                }
            }
            x
        } else if i > last {
            grid[last] + (mass.nodes[last].above / (1.0 - p)).ln() / surface.right_tail_lambda()
        } else {
            let left = mass.nodes[i - 1];
            let right = mass.nodes[i];
            let fraction = if upper {
                (left.above - target) / (left.above - right.above)
            } else {
                (target - left.below) / (right.below - left.below)
            };
            // Invert the integral of a linear density without subtracting close roots.
            let row = self.expiry.index * grid.len();
            let f0 = surface.f_nodes()[row + i - 1];
            let f1 = surface.f_nodes()[row + i];
            let root = ((1.0 - fraction) * f0 * f0 + fraction * f1 * f1).sqrt();
            let t = fraction * (f0 + f1) / (f0 + root);
            grid[i - 1] + t * surface.h()[i - 1]
        };
        match self.coordinate {
            Coordinate::Price => checked_quantile(x * self.expiry.forward()),
            Coordinate::Normalized => checked_quantile(x),
            Coordinate::LogMoneyness => Ok(checked_quantile(x)?.ln()),
        }
    }

    fn cumulative(&self) -> &Cumulative {
        self.expiry.surface.cumulative[self.expiry.index]
            .get_or_init(|| Cumulative::new(self.expiry))
    }

    // A finite log return can have a representable probability even when
    // its forward ratio rounds to zero. Evaluate the power law in log space.
    fn extreme_left_log_mass(&self, value: f64, x: f64) -> Option<f64> {
        if x >= f64::MIN_POSITIVE {
            return None;
        }
        let log_x = match self.coordinate {
            Coordinate::LogMoneyness if value.is_finite() => value,
            Coordinate::Price if value > 0.0 => value.ln() - self.expiry.forward().ln(),
            Coordinate::Normalized if value > 0.0 => value.ln(),
            _ => return None,
        };
        let surface = self.expiry.surface;
        let power = surface.left_tail_alpha() - 1.0;
        Some(self.cumulative().nodes[0].below.ln() + power * (log_x - surface.x_grid()[0].ln()))
    }

    fn tails(&self, value: f64, x: f64) -> Tails {
        if let Some(log_mass) = self.extreme_left_log_mass(value, x) {
            let below = log_mass.exp();
            return Tails {
                below,
                above: 1.0 - below,
            };
        }
        if x <= 0.0 {
            return Tails {
                below: 0.0,
                above: 1.0,
            };
        }
        let surface = self.expiry.surface;
        let grid = surface.x_grid();
        let last = grid.len() - 1;
        let mass = self.cumulative();
        if x < grid[0] {
            let below = mass.nodes[0].below * (x / grid[0]).powf(surface.left_tail_alpha() - 1.0);
            return Tails {
                below,
                above: 1.0 - below,
            };
        }
        if x > grid[last] {
            let above =
                mass.nodes[last].above * (-surface.right_tail_lambda() * (x - grid[last])).exp();
            return Tails {
                below: 1.0 - above,
                above,
            };
        }

        let i = grid.partition_point(|&k| k < x);
        if grid[i] == x {
            return mass.nodes[i];
        }
        let row = self.expiry.index * grid.len();
        let f0 = surface.f_nodes()[row + i - 1];
        let f1 = surface.f_nodes()[row + i];
        let dx = x - grid[i - 1];
        let dy = grid[i] - x;
        let f = (dy * f0 + dx * f1) / surface.h()[i - 1];
        Tails {
            below: (mass.nodes[i - 1].below + 0.5 * dx * (f0 + f) / mass.total).min(1.0),
            above: (mass.nodes[i].above + 0.5 * dy * (f + f1) / mass.total).min(1.0),
        }
    }
}

fn checked_quantile(value: f64) -> Result<f64> {
    if !value.is_finite() || value <= 0.0 {
        bail!(UnfoldError::invalid_input(
            "quantile outside the representable range, try log_returns()"
        ));
    }
    Ok(value)
}

#[derive(Clone, Copy, Debug, Default)]
struct Tails {
    below: f64,
    above: f64,
}

/// Integrate the fitted, nonnegative linear density from both wings once per expiry.
/// Solver tolerances and clipping can leave tiny jumps in adjacent call slopes.
/// Normalizing the accumulated mass keeps the CDF monotone across knots.
#[derive(Clone, Debug)]
pub(crate) struct Cumulative {
    nodes: Vec<Tails>,
    total: f64,
}

impl Cumulative {
    fn new(expiry: Expiry<'_>) -> Self {
        let surface = expiry.surface;
        let grid = surface.x_grid();
        let last = grid.len() - 1;
        let row = expiry.index * grid.len();
        let c = &surface.c_nodes()[row..];
        let f = &surface.f_nodes()[row..];
        let mut nodes = vec![Tails::default(); grid.len()];
        let put = (c[0] - (1.0 - grid[0])).max(0.0);
        nodes[0].below = surface.left_tail_alpha() * put / grid[0];
        nodes[last].above = surface.right_tail_lambda() * c[last].max(0.0);
        let area = |i: usize| 0.5 * surface.h()[i] * (f[i] + f[i + 1]);
        for i in 0..last {
            nodes[i + 1].below = nodes[i].below + area(i);
        }
        for i in (0..last).rev() {
            nodes[i].above = nodes[i + 1].above + area(i);
        }
        let total = nodes[last].below + nodes[last].above;
        for node in &mut nodes {
            node.below = (node.below / total).min(1.0);
            node.above = (node.above / total).min(1.0);
        }
        Self { nodes, total }
    }
}
