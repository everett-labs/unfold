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

use crate::american::TerminalPrices;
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
/// Missing calendar verdicts do not fail the report. See [`CalendarAudit::checked_pairs`]
/// and [`CalendarAudit::skipped_pairs`] for coverage across futures deliveries.
/// Compare [`AmericanCalendarAudit::checked_pairs`] with [`AmericanCalendarAudit::total_pairs`]
/// to assess fixed-strike coverage.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AuditReport {
    /// True when every check that ran passed its tolerance.
    pub passed: bool,
    /// Finiteness, slope bounds, convexity and slope continuity at the tail joins.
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
    /// Allowed deviation from nonnegative curvature and the slope bounds `[-1, 0]`,
    /// and the largest allowed absolute slope jump at either analytic tail.
    pub tolerance: f64,
    /// Whether all fitted price and density nodes are finite.
    pub all_finite: bool,
    /// Smallest left boundary slope across expiries.
    pub min_slope: f64,
    /// Largest right boundary slope across expiries.
    pub max_slope: f64,
    /// Magnitude of the most negative density node in the final solve before
    /// clipping, or zero if all nodes were nonnegative. Compared with [`Self::tolerance`].
    pub max_butterfly_violation: f64,
}

/// Probability mass and first moment of the terminal price ratio `S_T / F`.
///
/// Both integrals use the spline density and its analytic tails before probability
/// normalization. Slope jumps at the joins are checked separately by [`ShapeAudit`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DistributionAudit {
    /// True if both errors are within tolerance at every expiry.
    pub passed: bool,
    /// Absolute tolerance for both moment errors.
    pub tolerance: f64,
    /// Minimum density node after clipping, as used for integration. See
    /// [`ShapeAudit::max_butterfly_violation`] for the pre-clipping check.
    pub min_density: f64,
    /// Largest absolute deviation of integrated probability from one.
    pub max_mass_error: f64,
    /// Largest absolute deviation of the first moment of the forward ratio from one.
    pub max_mean_error: f64,
}

/// Ordering of normalized European-equivalent calls at fixed `K / F`.
///
/// Check knots, interior extrema and samples in both tails for consecutive maturities
/// on the same underlying. Futures comparisons require the same explicit delivery
/// and may span other deliveries. With no comparable pairs both results are `None`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CalendarAudit {
    /// Whether the largest observed decrease is within tolerance, if checked.
    pub passed: Option<bool>,
    /// Allowed decrease in normalized call value.
    pub tolerance: f64,
    /// Largest decrease, floored at zero, if any comparisons ran.
    pub max_violation: Option<f64>,
    /// Comparable pairs, including nonadjacent expiries on one delivery.
    pub checked_pairs: usize,
    /// Adjacent maturity transitions between independent deliveries.
    /// For A-B-A this is two, while `checked_pairs` is one.
    pub skipped_pairs: usize,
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
/// `tol` applies to shape (including slope jumps at the tail joins) and normalized
/// calendar checks. The mass and first moment each have a fixed absolute tolerance of `1e-4`.
///
/// For American spot options, `american_tol` sets a minimum tolerance in premium
/// units. The tick floor uses the smallest quote tick across the input chain.
/// Quotes without a tick inherit the chain default. Maturities must use the
/// surface's valuation time and match within `1e-12` years. Without shared
/// listed strikes at adjacent maturities, the fixed-strike check has no verdict.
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
    audit_validated(surface, chain, tol, american_tol, None)
}

pub(crate) fn audit_validated(
    surface: &Surface,
    chain: Option<&OptionChain>,
    tol: f64,
    american_tol: f64,
    cache: Option<&mut TerminalPrices<'_>>,
) -> Result<AuditReport> {
    let distribution = audit_distribution(surface);
    let shape = audit_shape(surface, tol);
    let multiple = surface.n_expiries() > 1;
    let calendar = multiple.then(|| audit_calendar(surface, tol));
    let spec = surface.spec();
    let american_calendar = (multiple && spec.is_american() && !spec.is_futures())
        .then(|| audit_american_calendar(surface, chain, american_tol, cache))
        .transpose()?;

    let passed = shape.passed
        && distribution.passed
        && calendar.and_then(|c| c.passed) != Some(false)
        && american_calendar.as_ref().and_then(|c| c.passed) != Some(false);

    Ok(AuditReport {
        passed,
        shape,
        distribution,
        calendar,
        american_calendar,
    })
}

struct TailMoments {
    left_mass: f64,
    left_mean: f64,
    right_mass: f64,
    right_mean: f64,
}

// Integrate the power-law put and exponential call densities evaluated by
// Surface::normalized_density. The masses also give the Robin slope targets.
fn tail_moments(surface: &Surface, j: usize) -> TailMoments {
    let grid = surface.x_grid();
    let last = grid.len() - 1;
    let calls = surface.calls_at(j);
    let alpha = surface.left_tail_alpha();
    let lambda = surface.right_tail_lambda();
    // Clip negative time value as in Cumulative::new, but preserve invalid inputs.
    let clip = |v: f64| if v.is_finite() { v.max(0.0) } else { v };
    let p0 = clip(calls[0] - (1.0 - grid[0]));
    let c_end = clip(calls[last]);
    TailMoments {
        left_mass: alpha * p0 / grid[0],
        left_mean: p0 * (alpha - 1.0),
        right_mass: lambda * c_end,
        right_mean: c_end * (1.0 + lambda * grid[last]),
    }
}

fn audit_shape(surface: &Surface, tolerance: f64) -> ShapeAudit {
    let all_finite = surface
        .c_nodes()
        .iter()
        .chain(surface.f_nodes())
        .all(|v| v.is_finite());
    // Curvature is linear between knots. For a convex call curve the extreme
    // slopes occur at the left and right boundaries.
    let max_butterfly_violation = (-surface.raw_min_density).max(0.0);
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
    let tails_match = (0..surface.n_expiries()).all(|j| {
        let tails = tail_moments(surface, j);
        let left_jump = (1.0 + surface.left_slopes()[j]) - tails.left_mass;
        let right_jump = -surface.right_slopes()[j] - tails.right_mass;
        left_jump.abs() <= tolerance && right_jump.abs() <= tolerance
    });
    let passed = all_finite
        && tails_match
        && surface.raw_min_density.is_finite()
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
    let grid = surface.x_grid();
    let min_density = surface
        .f_nodes()
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    let mut max_mass_error = 0.0_f64;
    let mut max_mean_error = 0.0_f64;
    // f64::max would otherwise discard NaN and hide a failed integration.
    let error = |value: f64| {
        if value.is_finite() {
            (value - 1.0).abs()
        } else {
            f64::INFINITY
        }
    };
    for j in 0..surface.n_expiries() {
        // Audit raw moments before the CDF normalizes away small mass errors.
        let mut interior_mass = 0.0;
        let mut interior_mean = 0.0;
        for (i, knots) in grid.windows(2).enumerate() {
            let segment = surface.segment(j, i);
            interior_mass += segment.mass();
            interior_mean += segment.first_moment(knots[0], knots[1]);
        }

        let tails = tail_moments(surface, j);
        let mass = tails.left_mass + interior_mass + tails.right_mass;
        let mean = tails.left_mean + interior_mean + tails.right_mean;
        max_mass_error = max_mass_error.max(error(mass));
        max_mean_error = max_mean_error.max(error(mean));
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

/// Compare normalized calls at fixed x = K/F. A positive near − far gap
/// is a calendar inversion. Inside each interval it can peak only at a
/// stationary point or at one of the two knots.
fn audit_calendar(surface: &Surface, tolerance: f64) -> CalendarAudit {
    let calendar = &surface.carry().calendar;
    let grid = surface.x_grid();
    let mut max_violation = 0.0_f64;
    for &(j, k) in &calendar.pairs {
        for (&near, &far) in surface.calls_at(j).iter().zip(surface.calls_at(k)) {
            max_violation = max_violation.max(near - far);
        }
    }

    let inversion = |j: usize, k: usize, x| {
        surface.normalized_call_at_expiry(j, x) - surface.normalized_call_at_expiry(k, x)
    };
    let extrema = find_subinterval_calendar_violations(
        grid,
        surface.c_nodes(),
        surface.f_nodes(),
        &calendar.pairs,
        0.0,
    );
    for (j, k, x) in extrema {
        max_violation = max_violation.max(inversion(j, k, x));
    }

    // The tails are non-polynomial. Sample ten points on the left and five on the right.
    let left = (0..10).map(|k| (0.05 + 0.90 * k as f64 / 9.0) * grid[0]);
    let right = [1.05, 1.25, 1.5, 2.0, 3.0].map(|multiple| grid[grid.len() - 1] * multiple);
    for &(j, k) in &calendar.pairs {
        for x in left.clone().chain(right) {
            max_violation = max_violation.max(inversion(j, k, x));
        }
    }
    let max_violation = (!calendar.pairs.is_empty()).then_some(max_violation);
    CalendarAudit {
        passed: max_violation.map(|v| v <= tolerance),
        tolerance,
        max_violation,
        checked_pairs: calendar.pairs.len(),
        skipped_pairs: calendar.skipped_pairs,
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

/// Compare American prices at fixed listed strikes, in contract units.
fn audit_american_calendar(
    surface: &Surface,
    chain: Option<&OptionChain>,
    american_tol: f64,
    mut cache: Option<&mut TerminalPrices<'_>>,
) -> Result<AmericanCalendarAudit> {
    let spot = surface.carry().s0;
    let tick_tol = chain.map_or(0.0, |input| {
        let tick = input
            .expiries
            .iter()
            .flat_map(|e| &e.quotes)
            .map(|q| q.tick.unwrap_or(input.tick))
            .reduce(f64::min)
            .expect("validated chain has at least one quote");
        (0.75 * tick).min(1e-4 * spot)
    });
    let mut report = AmericanCalendarAudit {
        passed: None,
        tolerance: american_tol.max(2e-5 * spot).max(tick_tol),
        max_violation: None,
        checked_pairs: 0,
        total_pairs: surface.n_expiries() - 1,
        comparisons: 0,
        worst: None,
    };
    let Some(chain) = chain else {
        return Ok(report);
    };

    // Match maturity, never the optional display label. Positive finite
    // strikes have the same ordering as their unsigned bit patterns.
    let mut listed = vec![BTreeSet::new(); surface.n_expiries()];
    for expiry in &chain.expiries {
        if let Some(j) = surface
            .maturities()
            .iter()
            .position(|&t| expiry.matches_maturity(t))
        {
            listed[j].extend(expiry.quotes.iter().map(|q| q.strike.to_bits()));
        }
    }
    let adjacent = surface.expiries().zip(surface.expiries().skip(1));
    for (j, (earlier, later)) in adjacent.enumerate() {
        let common: Vec<_> = listed[j]
            .intersection(&listed[j + 1])
            .map(|&bits| f64::from_bits(bits))
            .collect();
        if !common.is_empty() {
            report.check_pair(j, earlier, later, &common, cache.as_deref_mut())?;
        }
    }
    report.passed = report
        .max_violation
        .map(|violation| violation <= report.tolerance);
    Ok(report)
}

impl AmericanCalendarAudit {
    fn check_pair(
        &mut self,
        j: usize,
        earlier: Expiry<'_>,
        later: Expiry<'_>,
        strikes: &[f64],
        mut cache: Option<&mut TerminalPrices<'_>>,
    ) -> Result<()> {
        let near = CalendarPricers::new(earlier)?;
        let far = CalendarPricers::new(later)?;
        self.checked_pairs += 1;
        let maximum = self.max_violation.get_or_insert(0.0);
        for kind in [OptionKind::Call, OptionKind::Put] {
            for &strike in strikes {
                self.comparisons += 1;
                let mut price_lo = near
                    .coarse
                    .audit_price(kind, strike, cache.as_deref_mut())?;
                let mut price_hi = far.coarse.audit_price(kind, strike, cache.as_deref_mut())?;
                if price_lo - price_hi > maximum.max(0.1 * self.tolerance) {
                    price_lo = near.refined(kind, strike)?;
                    price_hi = far.refined(kind, strike)?;
                }

                let inversion = price_lo - price_hi;
                if inversion > *maximum {
                    *maximum = inversion;
                    self.worst = Some(AmericanCalendarWorst {
                        expiry_lo_index: j,
                        expiry_hi_index: j + 1,
                        expiry_lo: earlier.label().map(str::to_owned),
                        expiry_hi: later.label().map(str::to_owned),
                        strike,
                        kind,
                        price_lo,
                        price_hi,
                        inversion,
                    });
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::audit_surface;
    use crate::Surface;

    #[test]
    fn butterfly_audit_checks_raw_density_without_changing_the_distribution() -> crate::Result<()> {
        let violation = 1e-5;
        // The second expiry has zero clipped density and half its mass in each tail.
        let surface = Surface::two_knot_for_test([0.625, 0.125], -violation, 2.0, 4.0);
        let report = audit_surface(&surface, None, 1e-6, 0.0)?;
        assert_eq!(report.shape.max_butterfly_violation, violation);
        assert!(!report.shape.passed && !report.passed);
        assert!(report.distribution.passed);
        assert_eq!(report.distribution.min_density, 0.0);

        for (tol, passed) in [
            (violation * 0.99, false),
            (violation, true),
            (2.0 * violation, true),
        ] {
            let audit = audit_surface(&surface, None, tol, 0.0)?;
            assert_eq!(audit.shape.max_butterfly_violation, violation);
            assert_eq!(audit.shape.passed, passed);
            assert_eq!(audit.passed, passed);
            assert_eq!(audit.distribution, report.distribution);
        }
        Ok(())
    }

    // On [0.5, 1.5] the second expiry has slopes -7/8 and -1/8,
    // and time value 1/32 at each end. Both joins match at α = 2, λ = 4.
    fn robin_surface(alpha: f64, lambda: f64) -> Surface {
        Surface::two_knot_for_test([0.53125, 0.03125], 0.75, alpha, lambda)
    }

    #[test]
    fn robin_kinks_change_raw_mass_and_first_moment() -> crate::Result<()> {
        // Inferring tails from the interior slopes would give unit mass and mean
        // in both cases. Change just one analytic tail at a time.
        for (alpha, lambda, mass, mean) in [
            (3.0, 4.0, 1.0 + 1.0 / 16.0, 1.0 + 1.0 / 32.0),
            (2.0, 2.0, 1.0 - 1.0 / 16.0, 1.0 - 3.0 / 32.0),
        ] {
            let surface = robin_surface(alpha, lambda);
            assert_eq!(surface.left_slopes()[1], -0.875);
            assert_eq!(surface.right_slopes()[1], -0.125);
            let report = audit_surface(&surface, None, 1e-6, 0.0)?;
            let dist = report.distribution;
            assert_eq!(dist.min_density, 0.75);
            assert_eq!(report.shape.max_butterfly_violation, 0.0);
            assert!(!report.shape.passed && !dist.passed && !report.passed);
            assert_eq!(dist.max_mass_error, (mass - 1.0_f64).abs());
            assert_eq!(dist.max_mean_error, (mean - 1.0_f64).abs());

            let expiry = surface.expiry(1).expect("second expiry");
            let cdf = expiry.distribution().normalized();
            assert_eq!(cdf.cdf(0.5), (alpha / 16.0) / mass);
            assert_eq!(cdf.prob_above(1.5), (lambda / 32.0) / mass);
        }
        Ok(())
    }

    #[test]
    fn robin_jump_tolerance_is_inclusive_on_reaudit() -> crate::Result<()> {
        let jump = 1.0 / 65536.0;
        for surface in [
            robin_surface(2.0 + 16.0 * jump, 4.0),
            robin_surface(2.0, 4.0 + 32.0 * jump),
        ] {
            let strict = audit_surface(&surface, None, jump * 0.99, 0.0)?;
            let exact = audit_surface(&surface, None, jump, 0.0)?;
            assert!(!strict.shape.passed && !strict.passed);
            assert!(exact.shape.passed && exact.passed);
            assert!(strict.distribution.passed);
            assert_eq!(strict.distribution, exact.distribution);
        }
        Ok(())
    }

    #[test]
    fn robin_zero_and_clipped_time_values_contribute_nothing() -> crate::Result<()> {
        for calls in [[0.5, 0.0], [0.49, -0.01]] {
            let surface = Surface::two_knot_for_test(calls, 1.0, 2.0, 4.0);
            let report = audit_surface(&surface, None, 1e-12, 0.0)?;
            assert!(report.shape.passed && report.distribution.passed);
            assert_eq!(report.distribution.max_mass_error, 0.0);
            assert_eq!(report.distribution.max_mean_error, 0.0);
        }
        Ok(())
    }

    #[test]
    fn robin_nonfinite_inputs_cannot_disappear_in_maxima() -> crate::Result<()> {
        for surface in [
            Surface::two_knot_for_test([f64::NAN, 0.0], 1.0, 2.0, 4.0),
            Surface::two_knot_for_test([0.5, f64::NEG_INFINITY], 1.0, 2.0, 4.0),
            Surface::two_knot_for_test([0.5, 0.0], f64::NAN, 2.0, 4.0),
            robin_surface(f64::NAN, 4.0),
            robin_surface(2.0, f64::INFINITY),
        ] {
            let report = audit_surface(&surface, None, 1e-6, 0.0)?;
            assert!(!report.shape.passed && !report.distribution.passed);
        }
        Ok(())
    }
}
