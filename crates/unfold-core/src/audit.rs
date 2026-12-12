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

//! Shape, distribution and calendar checks on the fitted surface.

use std::collections::BTreeSet;

use serde::Deserialize;
use serde::Serialize;

use crate::chain::OptionChain;
use crate::chain::OptionKind;
use crate::error::Result;
use crate::expiry::Expiry;
use crate::expiry::Pricer;
use crate::spline_qp::Surface;
use crate::spline_qp::find_subinterval_calendar_violations;
use crate::validation::non_negative;

/// Shape, distribution and calendar checks returned in [`Fit::audit`](crate::Fit::audit).
///
/// A report can pass even if no adjacent expiries share a listed strike.
/// Compare [`AmericanCalendarAudit::checked_pairs`] with [`AmericanCalendarAudit::total_pairs`]
/// to assess fixed-strike coverage.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AuditReport {
    /// True when every check that ran passed its tolerance.
    pub passed: bool,
    /// Finiteness, slope bounds and convexity of the fitted calls.
    pub shape: ShapeAudit,
    /// Probability mass and first moment across all expiries.
    pub distribution: DistributionAudit,
    /// Normalized calls at fixed `K / F`. Absent for a single expiry.
    pub calendar: Option<CalendarAudit>,
    /// Present only for American spot options with multiple expiries.
    /// The inner verdict is `None` if no strikes could be compared.
    pub american_calendar: Option<AmericanCalendarAudit>,
}

/// Monotonicity and convexity of the normalized European-equivalent call curve.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ShapeAudit {
    /// True if nodes and boundary slopes are finite and shape violations are within tolerance.
    pub passed: bool,
    /// Allowed deviation from nonnegative curvature and the slope bounds `[-1, 0]`.
    pub tolerance: f64,
    /// Whether all fitted price and density nodes are finite.
    pub all_finite: bool,
    /// Smallest left boundary slope across expiries.
    pub min_slope: f64,
    /// Largest right boundary slope across expiries.
    pub max_slope: f64,
    /// Magnitude of the most negative node density after clipping, or zero.
    /// Negative values removed during fitting are invisible to this check.
    pub max_butterfly_violation: f64,
}

/// Probability mass and first moment of the terminal price ratio `S_T / F`.
///
/// Both integrals include the tails and use the density before probability normalization.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DistributionAudit {
    /// True if both errors are within tolerance at every expiry.
    pub passed: bool,
    /// Absolute tolerance for both moment errors.
    pub tolerance: f64,
    /// Minimum fitted node density after clipping. Its sign is checked in [`ShapeAudit`].
    pub min_density: f64,
    /// Largest absolute deviation of integrated probability from one.
    pub max_mass_error: f64,
    /// Largest absolute deviation of the first moment of the forward ratio from one.
    pub max_mean_error: f64,
}

/// Ordering of normalized European-equivalent calls at fixed `K / F`.
///
/// Each adjacent pair is checked at spline knots, interior extrema and samples in both tails.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CalendarAudit {
    /// True if the largest observed decrease is within tolerance.
    pub passed: bool,
    /// Allowed decrease in normalized call value.
    pub tolerance: f64,
    /// Largest decrease from an earlier to a later expiry, or zero.
    pub max_violation: f64,
    /// All adjacent expiry pairs on the fitted surface.
    pub checked_pairs: usize,
}

/// Fixed-strike calendar check for American spot options.
///
/// For each adjacent pair, the audit reprices calls and puts at every shared strike.
///
/// | Comparisons | `passed` | `max_violation` |
/// | --- | --- | --- |
/// | No chain or no common strikes | `None` | `None` |
/// | Prices ordered | `Some(true)` | `Some(0.0)` |
/// | Largest inversion within tolerance | `Some(true)` | `Some(inversion)` |
/// | Largest inversion above tolerance | `Some(false)` | `Some(inversion)` |
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AmericanCalendarAudit {
    /// Verdict for the comparisons actually made. Absent when none were possible.
    pub passed: Option<bool>,
    /// Effective tolerance in premium units, including the spot and tick floors.
    pub tolerance: f64,
    /// Largest price inversion in premium units, if any comparisons ran.
    pub max_violation: Option<f64>,
    /// Adjacent expiry pairs with at least one common listed strike.
    pub checked_pairs: usize,
    /// All adjacent expiry pairs on the fitted surface.
    pub total_pairs: usize,
    /// One comparison per pair, common strike and option kind. Tree refinements do not count
    /// twice.
    pub comparisons: usize,
    /// Largest positive inversion, even within tolerance. `None` if no inversion was observed.
    pub worst: Option<AmericanCalendarWorst>,
}

/// The largest observed drop in American premium from one expiry to the next.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AmericanCalendarWorst {
    /// Zero-based index of the earlier expiry on the fitted surface.
    pub expiry_lo_index: usize,
    /// Zero-based index of the later expiry on the fitted surface.
    pub expiry_hi_index: usize,
    /// Earlier expiry label, if supplied.
    pub expiry_lo: Option<String>,
    /// Later expiry label, if supplied.
    pub expiry_hi: Option<String>,
    /// Strike common to both expiries.
    pub strike: f64,
    /// Call or put used for both prices.
    pub kind: OptionKind,
    /// Audited American premium at the earlier expiry.
    pub price_lo: f64,
    /// Audited American premium at the later expiry.
    pub price_hi: f64,
    /// Positive difference `price_lo - price_hi` in premium units.
    pub inversion: f64,
}

/// Check a fitted surface for shape, distribution and calendar violations.
///
/// `tol` applies to shape and normalized calendar checks. The mass and first
/// moment each have a fixed absolute tolerance of `1e-4`.
///
/// For American spot options, `american_tol` sets a minimum tolerance in premium
/// units. The chain supplies the tick size and listed strikes. Maturities must use
/// the surface's valuation time and match within `1e-12` years. Without shared
/// strikes at adjacent fitted maturities, the fixed-strike check has no verdict.
///
/// # Errors
///
/// Rejects invalid chains, contract conventions that differ from the surface,
/// negative or non-finite tolerances and failed price queries. A completed
/// check that finds a violation returns a report with [`AuditReport::passed`] set to `false`.
pub fn audit_surface(
    surface: &Surface,
    chain: Option<&OptionChain>,
    tol: f64,
    american_tol: f64,
) -> Result<AuditReport> {
    non_negative("tol", tol)?;
    non_negative("american_tol", american_tol)?;
    if let Some(input) = chain {
        input.validate_for(surface.spec())?;
    }
    audit_validated(surface, chain, tol, american_tol)
}

pub(crate) fn audit_validated(
    surface: &Surface,
    chain: Option<&OptionChain>,
    tol: f64,
    american_tol: f64,
) -> Result<AuditReport> {
    let distribution = audit_distribution(surface);
    let shape = audit_shape(surface, distribution.min_density, tol);
    let multiple = surface.n_expiries() > 1;
    let calendar = multiple.then(|| audit_calendar(surface, tol));
    let spec = surface.spec();
    let american_calendar = (multiple && spec.is_american() && !spec.is_futures())
        .then(|| audit_american_calendar(surface, chain, american_tol))
        .transpose()?;

    let passed = shape.passed
        && distribution.passed
        && calendar.is_none_or(|c| c.passed)
        && american_calendar.as_ref().and_then(|c| c.passed) != Some(false);

    Ok(AuditReport {
        passed,
        shape,
        distribution,
        calendar,
        american_calendar,
    })
}

fn audit_shape(surface: &Surface, min_density: f64, tolerance: f64) -> ShapeAudit {
    let all_finite = surface
        .c_nodes()
        .iter()
        .chain(surface.f_nodes())
        .all(|v| v.is_finite());
    // Curvature is linear between knots. For a convex call curve the extreme
    // slopes occur at the left and right boundaries.
    let max_butterfly_violation = (-min_density).max(0.0);
    let min_slope = surface
        .left_slopes()
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    let max_slope = surface
        .right_slopes()
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let passed = all_finite
        && max_butterfly_violation <= tolerance
        && min_slope.is_finite()
        && max_slope.is_finite()
        && min_slope >= -1.0 - tolerance
        && max_slope <= tolerance;

    ShapeAudit {
        passed,
        tolerance,
        all_finite,
        min_slope,
        max_slope,
        max_butterfly_violation,
    }
}

fn audit_distribution(surface: &Surface) -> DistributionAudit {
    let n = surface.n_expiries();
    let m = surface.n_grid();
    let x_grid = surface.x_grid();
    let h = surface.h();
    let c_nodes = surface.c_nodes();
    let f_nodes = surface.f_nodes();
    let min_density = f_nodes.iter().copied().fold(f64::INFINITY, f64::min);

    // Integrate the linear density and both analytic tails over (0, infinity).
    let x0 = x_grid[0];
    let x_end = x_grid[m - 1];
    let mut max_mass_error = 0.0_f64;
    let mut max_mean_error = 0.0_f64;
    for j in 0..n {
        let row = j * m;
        let mut mass_int = 0.0;
        let mut mean_int = 0.0;
        for i in 0..(m - 1) {
            let f0 = f_nodes[row + i];
            let f1 = f_nodes[row + i + 1];
            let hi = h[i];
            let xm = x_grid[i];
            let xp = x_grid[i + 1];
            mass_int += 0.5 * hi * (f0 + f1);
            mean_int += (hi / 6.0) * ((2.0 * xm + xp) * f0 + (xm + 2.0 * xp) * f1);
        }
        let left_slope = surface.left_slopes()[j];
        let right_slope = surface.right_slopes()[j];
        let mass_left = (1.0 + left_slope).max(0.0);
        let mean_left = (1.0 - c_nodes[row] + x0 * left_slope).max(0.0);
        let mass_right = (-right_slope).max(0.0);
        let mean_right = (c_nodes[row + m - 1] - x_end * right_slope).max(0.0);

        let tot_mass = mass_left + mass_int + mass_right;
        let tot_mean = mean_left + mean_int + mean_right;
        max_mass_error = max_mass_error.max((tot_mass - 1.0).abs());
        max_mean_error = max_mean_error.max((tot_mean - 1.0).abs());
    }

    let tolerance = 1e-4;
    DistributionAudit {
        passed: max_mass_error <= tolerance && max_mean_error <= tolerance,
        tolerance,
        min_density,
        max_mass_error,
        max_mean_error,
    }
}

fn audit_calendar(surface: &Surface, tolerance: f64) -> CalendarAudit {
    let n = surface.n_expiries();
    let m = surface.n_grid();
    let x_grid = surface.x_grid();
    let c_nodes = surface.c_nodes();
    let f_nodes = surface.f_nodes();

    // Evaluate knots, analytic subinterval extrema and samples in both tails.
    let mut max_violation = 0.0_f64;
    for j in 0..(n - 1) {
        for i in 0..m {
            let d = c_nodes[(j + 1) * m + i] - c_nodes[j * m + i];
            if -d > max_violation {
                max_violation = -d;
            }
        }
    }
    let cuts = find_subinterval_calendar_violations(x_grid, c_nodes, f_nodes, n, 0.0);
    for (j, x_star) in cuts {
        let val = surface.normalized_call_at_expiry(j + 1, x_star)
            - surface.normalized_call_at_expiry(j, x_star);
        if -val > max_violation {
            max_violation = -val;
        }
    }
    let mut tail_x = Vec::with_capacity(15);
    for k in 0..10 {
        let u = 0.05 + 0.90 * (k as f64) / 9.0;
        tail_x.push(u * x_grid[0]);
    }
    for &mult in &[1.05, 1.25, 1.5, 2.0, 3.0] {
        tail_x.push(x_grid[m - 1] * mult);
    }
    for j in 0..(n - 1) {
        for &xt in &tail_x {
            let d = surface.normalized_call_at_expiry(j + 1, xt)
                - surface.normalized_call_at_expiry(j, xt);
            if -d > max_violation {
                max_violation = -d;
            }
        }
    }
    CalendarAudit {
        passed: max_violation <= tolerance,
        tolerance,
        max_violation,
        checked_pairs: n - 1,
    }
}

/// Each resolution has its own lazy tree. Reprice the candidates that could
/// set the maximum on adjacent even and odd grids to reduce lattice oscillation.
struct CalendarPricers<'a> {
    coarse: Pricer<'a>,
    even: Pricer<'a>,
    odd: Pricer<'a>,
}

impl<'a> CalendarPricers<'a> {
    fn new(expiry: Expiry<'a>) -> Result<Self> {
        Ok(Self {
            coarse: expiry.pricer().with_min_tree_steps(75)?,
            even: expiry.pricer().with_min_tree_steps(200)?,
            odd: expiry.pricer().with_min_tree_steps(201)?,
        })
    }

    fn refined(&self, kind: OptionKind, strike: f64) -> Result<f64> {
        Ok(self
            .even
            .price(kind, strike)?
            .midpoint(self.odd.price(kind, strike)?))
    }
}

fn audit_american_calendar(
    surface: &Surface,
    chain: Option<&OptionChain>,
    american_tol: f64,
) -> Result<AmericanCalendarAudit> {
    let n = surface.n_expiries();
    let mut checked_pairs = 0;
    let mut comparisons = 0;
    let mut max_inversion = 0.0_f64;
    let mut worst = None;
    let s0_ref = surface.carry().s0;
    let tick_tol = chain.map_or(0.0, |ch| (0.75 * ch.tick).min(1e-4 * s0_ref));
    let tolerance = american_tol.max(2e-5 * s0_ref).max(tick_tol);

    if let Some(ch) = chain {
        let mut strikes_by_exp: Vec<BTreeSet<u64>> = vec![BTreeSet::new(); n];
        for e in &ch.expiries {
            if let Some(j) = surface
                .maturities()
                .iter()
                .position(|&t| e.matches_maturity(t))
            {
                strikes_by_exp[j].extend(e.quotes.iter().map(|q| q.strike.to_bits()));
            }
        }
        let adjacent = surface.expiries().zip(surface.expiries().skip(1));
        for (j, (earlier, later)) in adjacent.enumerate() {
            let common: Vec<f64> = strikes_by_exp[j]
                .intersection(&strikes_by_exp[j + 1])
                .map(|&b| f64::from_bits(b))
                .collect();
            if common.is_empty() {
                continue;
            }
            checked_pairs += 1;
            // Keep the audit independent of the fit's tree discretization.
            let lo = CalendarPricers::new(earlier)?;
            let hi = CalendarPricers::new(later)?;
            for kind in [OptionKind::Call, OptionKind::Put] {
                for &k in &common {
                    comparisons += 1;
                    let mut lo_v = lo.coarse.price(kind, k)?;
                    let mut hi_v = hi.coarse.price(kind, k)?;
                    let mut inv = lo_v - hi_v;
                    if inv > max_inversion.max(0.1 * tolerance) {
                        lo_v = lo.refined(kind, k)?;
                        hi_v = hi.refined(kind, k)?;
                        inv = lo_v - hi_v;
                    }
                    if inv > max_inversion {
                        max_inversion = inv;
                        worst = Some(AmericanCalendarWorst {
                            expiry_lo_index: j,
                            expiry_hi_index: j + 1,
                            expiry_lo: earlier.label().map(str::to_owned),
                            expiry_hi: later.label().map(str::to_owned),
                            strike: k,
                            kind,
                            price_lo: lo_v,
                            price_hi: hi_v,
                            inversion: inv,
                        });
                    }
                }
            }
        }
    }

    let max_violation = (comparisons > 0).then_some(max_inversion);
    Ok(AmericanCalendarAudit {
        passed: max_violation.map(|v| v <= tolerance),
        tolerance,
        max_violation,
        checked_pairs,
        total_pairs: n - 1,
        comparisons,
        worst,
    })
}
