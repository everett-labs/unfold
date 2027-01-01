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

//! Shape, distribution and calendar checks on the fitted surface.

use serde::Deserialize;
use serde::Serialize;

use crate::contract::OptionKind;
use crate::ir::chain::PreparedChain;
use crate::pricing::american::TerminalPrices;
use crate::pricing::calendar::AmericanCalendarCheck;
use crate::pricing::calendar::CalendarInversion;
use crate::pricing::calendar::CalendarPricers;
use crate::pricing::calendar::check_american_calendar;
use crate::pricing::calendar::violations;
use crate::pricing::clock::increasing_atm_variances;
use crate::pricing::clock::variance_clock;
use crate::pricing::shape::SplineMeasurement;
use crate::query::cache::QuerySurface;
use crate::query::expiry::listed_expiries;
use crate::support::error::Result;
use crate::support::error::UnfoldError;

pub(crate) const DEFAULT_SHAPE_TOLERANCE: f64 = 1e-6;

/// Fixed-strike calendar check for American spot and futures options.
///
/// The audit reprices calls and puts at every shared listed strike for consecutive
/// spot expiries or consecutive expiries within each explicit futures delivery.
/// Other deliveries may lie between the two expiries on the surface.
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
    /// Effective tolerance in premium units, including price-scale and tick floors.
    pub tolerance: f64,
    /// Largest price inversion in premium units, if any comparisons ran.
    pub max_violation: Option<f64>,
    /// Comparable pairs with at least one common listed strike.
    pub checked_pairs: usize,
    /// All comparable pairs on the fitted surface, including those without shared strikes.
    pub total_pairs: usize,
    /// One comparison per pair, common strike and option kind. Tree refinements do not count
    /// twice.
    pub comparisons: usize,
    /// Largest positive inversion, even within tolerance. `None` if no inversion was observed.
    pub worst: Option<AmericanCalendarWorst>,
}

/// The largest observed drop in American premium between comparable expiries.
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

impl From<AmericanCalendarCheck> for AmericanCalendarAudit {
    fn from(check: AmericanCalendarCheck) -> Self {
        Self {
            passed: check.passed,
            tolerance: check.tolerance,
            max_violation: check.max_violation,
            checked_pairs: check.checked_pairs,
            total_pairs: check.total_pairs,
            comparisons: check.comparisons,
            worst: check.worst.map(Into::into),
        }
    }
}

impl From<CalendarInversion> for AmericanCalendarWorst {
    fn from(worst: CalendarInversion) -> Self {
        Self {
            expiry_lo_index: worst.expiry_lo_index,
            expiry_hi_index: worst.expiry_hi_index,
            expiry_lo: worst.expiry_lo,
            expiry_hi: worst.expiry_hi,
            strike: worst.strike,
            kind: worst.kind,
            price_lo: worst.price_lo,
            price_hi: worst.price_hi,
            inversion: worst.inversion,
        }
    }
}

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
    /// Finiteness, nonnegative prices, slope bounds, convexity and continuity at both joins.
    pub shape: ShapeAudit,
    /// Probability mass and first moment across all expiries.
    pub distribution: DistributionAudit,
    /// Normalized calls at fixed `K / F`. Absent for a single expiry.
    pub calendar: Option<CalendarAudit>,
    /// Present for American options with multiple spot expiries or at least
    /// two futures expiries on the same explicit delivery.
    /// The inner verdict is `None` if no strikes could be compared.
    pub american_calendar: Option<AmericanCalendarAudit>,
}

/// Monotonicity and convexity of the normalized European-equivalent call curve.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ShapeAudit {
    /// True if each curve is finite at positive strikes, its density is bounded
    /// below and shape violations are within tolerance. Negative premiums
    /// or densities outside the query roundoff bounds always fail, even
    /// when the requested audit tolerance is looser.
    pub passed: bool,
    /// Allowed deviation from nonnegative curvature and the slope bounds `[-1, 0]`,
    /// and in the price, slope and density at each analytic tail join.
    pub tolerance: f64,
    /// Whether fitted prices, slopes and densities are finite.
    pub all_finite: bool,
    /// Smallest slope across all expiries and strikes, including tail limits.
    pub min_slope: f64,
    /// Largest slope across all expiries and strikes, including tail limits.
    pub max_slope: f64,
    /// Magnitude of the most negative raw density at knots and tail joins,
    /// or zero if all are nonnegative. An unbounded negative density as strike
    /// approaches zero fails [`Self::passed`] independently of this finite measure.
    pub max_butterfly_violation: f64,
}

/// Probability mass and first moment of the terminal price ratio `S_T / F`.
///
/// Both integrals use the raw density, including analytic tails, before treatment of
/// solver residuals or normalization. [`ShapeAudit`] checks both joins separately.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DistributionAudit {
    /// True if both errors are within tolerance at every expiry.
    pub passed: bool,
    /// Absolute tolerance for both moment errors.
    pub tolerance: f64,
    /// Minimum knot density after resolving solver residuals at zero, as in
    /// [`crate::Distribution`]. [`ShapeAudit::max_butterfly_violation`] uses the raw values.
    pub min_density: f64,
    /// Largest absolute deviation of integrated probability from one.
    pub max_mass_error: f64,
    /// Largest absolute deviation of the first moment of the forward ratio from one.
    pub max_mean_error: f64,
}

/// Ordering of normalized European-equivalent calls at fixed `K / F`.
///
/// Check all knots, interior extrema and both analytic tails for consecutive maturities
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

pub(crate) fn audit_surface_ref(
    surface: QuerySurface<'_>,
    chain: Option<&PreparedChain<'_>>,
    tol: f64,
    american_tol: f64,
    cache: Option<&mut TerminalPrices>,
) -> Result<AuditReport> {
    let (shape, distribution) = audit_curves(surface, tol);
    let multiple = surface.n_expiries() > 1;
    let calendar = multiple.then(|| audit_calendar(surface, tol));
    let spec = surface.spec;
    let american_calendar = (multiple
        && spec.is_american()
        && !surface.carry.calendar.pairs().is_empty())
    .then(|| {
        let tick = chain.map_or(0.0, PreparedChain::min_tick);
        let tolerance = CalendarPricers::surface_tolerance(surface.carry, tick, american_tol);
        check_american_calendar(surface.pricing, chain, tolerance, cache)
            .map(AmericanCalendarAudit::from)
    })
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

pub(crate) fn validate_restored(surface: QuerySurface<'_>) -> Result<()> {
    // Reject disconnected or economically unusable curves, leaving tighter
    // tolerances and cross-expiry comparisons to audit_surface.
    // Each derivative divides by another knot spacing and amplifies rounding.
    const PRICE_JOIN: f64 = 1e-6;
    const SLOPE_JOIN: f64 = 1e-5;
    const DENSITY_JOIN: f64 = 1e-4;
    const SLOPE_SLACK: f64 = 1e-2;
    for (j, expiry) in listed_expiries(surface).enumerate() {
        let curve = surface.curve(j);
        let m = SplineMeasurement::measure(curve);
        let forward = expiry.forward();
        let distribution = expiry.distribution();
        let representable = |u: f64| {
            let strike = u * forward;
            strike > 0.
                && strike.is_finite()
                && (curve.density(u) / forward).is_finite()
                && (distribution.normalized().density(u) / forward).is_finite()
        };
        if !m.all_finite
                || m.unbounded_negative_left_tail
                || surface.resolve_zero(m.min_premium) < 0.
                || resolve_density(m.min_density) < 0.
                || m.join_price_error > PRICE_JOIN
                || m.join_slope_error > SLOPE_JOIN
                || m.join_density_error > DENSITY_JOIN
                || m.min_slope < -1. - SLOPE_SLACK
                || m.max_slope > SLOPE_SLACK
                || !(0.9..=1.1).contains(&m.mass)
                || !(0.5..=1.5).contains(&m.mean)
                || !forward.recip().is_finite()
                || !representable(1.)
                || !curve.breaks().iter().copied().all(representable)
                || !expiry
                    .checked_total_mass()
                    .is_ok_and(|v| v.is_finite() && v > 0.)
                // The smallest quantile can be finite only in log units.
                || distribution.log_returns().quantile(f64::from_bits(1)).is_none()
                || distribution.quantile(1. - f64::EPSILON / 2.).is_none()
        {
            exn::bail!(UnfoldError::invalid_input("unsafe curve").with_expiry_indices(vec![j]));
        }
    }
    let selection = surface.quote_selection;
    for pair in surface.carry.calendar.pairs() {
        let (i, j) = (pair.earlier, pair.later);
        if selection[i] != selection[j] || !surface.curve(i).nests_within(surface.curve(j)) {
            exn::bail!(
                UnfoldError::invalid_input("inconsistent delivery").with_expiry_indices([i, j])
            );
        }
    }
    for group in surface.carry.calendar.groups() {
        let indices = group.expiries();
        let clock = increasing_atm_variances(surface.data, indices.iter().copied());
        if !clock.iter().all(|v| v.is_finite())
            || !clock.windows(2).all(|p| p[0] < p[1])
            || (indices.len() > 1 && variance_clock(surface.data, indices, &clock).is_none())
        {
            exn::bail!(UnfoldError::invalid_input("invalid variance clock"));
        }
    }
    if surface.spec.is_american() {
        for group in surface.carry.calendar.groups() {
            let clock = surface.pricing.tree_clock_for(group.id());
            if !clock.variances.iter().all(|v| v.is_finite())
                || !clock.variances.windows(2).all(|p| p[0] < p[1])
            {
                exn::bail!(UnfoldError::invalid_input("invalid tree variance clock"));
            }
        }
    }
    Ok(())
}

/// Differentiation amplifies small price errors. Use the same boundary
/// as the shape audit for knot densities, before any interpolation or
/// integration. Tail premiums use the tighter price boundary instead.
pub(super) fn resolve_density(value: f64) -> f64 {
    if (-DEFAULT_SHAPE_TOLERANCE..0.0).contains(&value) {
        0.0
    } else {
        value
    }
}

fn audit_curves(surface: QuerySurface<'_>, tolerance: f64) -> (ShapeAudit, DistributionAudit) {
    let mut all_finite = true;
    let mut tails_valid = true;
    let mut min_premium = 0.0_f64;
    let mut min_slope = -1.0_f64;
    let mut max_slope = 0.0_f64;
    let mut min_density = f64::INFINITY;
    let mut max_mass_error = 0.0_f64;
    let mut max_mean_error = 0.0_f64;

    for j in 0..surface.n_expiries() {
        let curve = surface.curve(j);
        let measured = SplineMeasurement::measure(curve);
        all_finite &= measured.all_finite;
        tails_valid &= !measured.unbounded_negative_left_tail
            && measured.join_price_error <= tolerance
            && measured.join_slope_error <= tolerance
            && measured.join_density_error <= tolerance;
        min_premium = min_premium.min(measured.min_premium);
        min_density = min_density.min(measured.min_density);
        min_slope = min_slope.min(measured.min_slope);
        max_slope = max_slope.max(measured.max_slope);
        // f64::max discards NaNs, so fail explicitly on an invalid integral.
        let error = |v: f64| {
            if v.is_finite() {
                (v - 1.0).abs()
            } else {
                f64::INFINITY
            }
        };
        max_mass_error = max_mass_error.max(error(measured.mass));
        max_mean_error = max_mean_error.max(error(measured.mean));
    }
    let max_butterfly_violation = (-min_density).max(0.0);
    let resolved_min_density = resolve_density(min_density);
    let shape = ShapeAudit {
        passed: all_finite
            && tails_valid
            && min_premium >= -tolerance
            && surface.resolve_zero(min_premium) >= 0.0
            && resolved_min_density >= 0.0
            && max_butterfly_violation <= tolerance
            && min_slope >= -1.0 - tolerance
            && max_slope <= tolerance,
        tolerance,
        all_finite,
        min_slope,
        max_slope,
        max_butterfly_violation,
    };
    let tolerance = 1e-4;
    let distribution = DistributionAudit {
        passed: max_mass_error <= tolerance && max_mean_error <= tolerance,
        tolerance,
        min_density: resolved_min_density,
        max_mass_error,
        max_mean_error,
    };
    (shape, distribution)
}

/// Compare only consecutive expiries in a delivery. Use zero as the
/// reporting threshold so a later audit can apply a stricter tolerance.
fn audit_calendar(surface: QuerySurface<'_>, tolerance: f64) -> CalendarAudit {
    let calendar = &surface.carry.calendar;
    let pairs = calendar.pairs();
    let mut max_violation = 0.0_f64;
    for pair in pairs {
        for (_, gap) in violations(surface.curve(pair.earlier), surface.curve(pair.later), 0.0) {
            max_violation = if gap.is_finite() {
                max_violation.max(gap)
            } else {
                f64::INFINITY
            };
        }
    }
    let max_violation = (!pairs.is_empty()).then_some(max_violation);
    CalendarAudit {
        passed: max_violation.map(|v| v <= tolerance),
        tolerance,
        max_violation,
        checked_pairs: pairs.len(),
        skipped_pairs: calendar.skipped_pairs(),
    }
}

#[cfg(test)]
mod tests;
