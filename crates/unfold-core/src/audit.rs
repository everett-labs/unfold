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
use crate::chain::DeliveryPair;
use crate::chain::OptionChain;
use crate::chain::OptionKind;
use crate::chain::PreparedChain;
use crate::error::Result;
use crate::error::ResultContextExt;
use crate::expiry::CalendarPricers;
use crate::expiry::Expiry;
use crate::expiry::resolve_density;
use crate::spline_qp::Curve;
use crate::spline_qp::Surface;
use crate::spline_qp::stationary;
use crate::spline_qp::violations;
use crate::validation::non_negative;

pub(crate) const DEFAULT_SHAPE_TOLERANCE: f64 = 1e-6;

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

/// Check a fitted surface for shape, distribution and calendar violations.
///
/// `tol` applies to shape (including price, slope and density at the joins) and normalized
/// calendar checks. The mass and first moment each have a fixed absolute tolerance of `1e-4`.
///
/// For American options, `american_tol` sets a minimum tolerance in premium units.
/// The price scale is spot or the smallest forward among comparable futures pairs.
/// The tick floor uses the smallest quote tick across the chain, including inherited
/// defaults. Measure maturities from the same valuation time. Quotes must match
/// maturity within `1e-12` years and, for futures, the explicit delivery ID.
/// Without a chain or shared strikes the fixed-strike check has no verdict.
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
    let prepared = chain
        .map(|input| input.prepare_for(surface.spec()))
        .transpose()?;
    audit_validated(surface, prepared.as_ref(), tol, american_tol, None)
}

pub(crate) fn audit_validated(
    surface: &Surface,
    chain: Option<&PreparedChain<'_>>,
    tol: f64,
    american_tol: f64,
    cache: Option<&mut TerminalPrices>,
) -> Result<AuditReport> {
    let (shape, distribution) = audit_curves(surface, tol);
    let multiple = surface.n_expiries() > 1;
    let calendar = multiple.then(|| audit_calendar(surface, tol));
    let spec = surface.spec();
    let american_calendar = (multiple
        && spec.is_american()
        && !surface.carry().calendar.pairs().is_empty())
    .then(|| {
        let tick = chain.map_or(0.0, PreparedChain::min_tick);
        let tolerance = CalendarPricers::surface_tolerance(surface.carry(), tick, american_tol);
        audit_american_calendar(surface, chain, tolerance, cache)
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

/// Differentiate the actual price polynomials and integrate the raw
/// density. Using the query CDF here would hide mass and convexity errors.
pub(crate) struct CurveMeasurement {
    pub all_finite: bool,
    pub unbounded_negative_left_tail: bool,
    pub join_price_error: f64,
    pub join_slope_error: f64,
    pub join_density_error: f64,
    pub min_premium: f64,
    pub min_slope: f64,
    pub max_slope: f64,
    pub min_density: f64,
    pub mass: f64,
    pub mean: f64,
}

pub(crate) fn measure_curve(curve: &Curve) -> CurveMeasurement {
    let mut all_finite = true;
    let mut join_price_error = 0.0_f64;
    let mut join_slope_error = 0.0_f64;
    let mut join_density_error = 0.0_f64;
    let mut min_premium = 0.0_f64;
    let mut min_slope = -1.0_f64;
    let mut max_slope = 0.0_f64;
    let mut min_density = f64::INFINITY;
    let grid = curve.breaks();
    let (l, r) = (grid[0], grid[grid.len() - 1]);
    let (power, rate) = curve.tails();
    let left = power * curve.put / l;
    // Curve::eval multiplies the decayed premium by rate twice in this
    // order. Finiteness at the join bounds both products everywhere to its right.
    let right = rate * curve.right;
    let mut mass = left + right;
    let mut mean = (power - 1.0) * curve.put + curve.right * (1.0 + rate * r);

    // The power-law put and exponential call have monotone derivatives
    // outside the joins, so their extrema are at the joins or limits.
    // For power below two, x^(power - 2) diverges at zero. Even a
    // negative put within solver tolerance makes density unbounded below.
    let unbounded_negative_left_tail = power < 2. && curve.put < 0.;
    // The grid straddles the forward. The smallest tail premiums
    // are therefore attained at the joins or at the zero limits.
    min_premium = min_premium.min(curve.put).min(curve.right);
    let tails = [
        (l, 1.0 - l + curve.put, left - 1.0, left * (power - 1.0) / l),
        (r, curve.right, -right, rate * right),
    ];
    for (x, call, slope, density) in tails {
        all_finite &= [call, slope, density].into_iter().all(f64::is_finite);
        let error = |a: f64, b: f64| {
            let delta = (a - b).abs();
            if delta.is_finite() {
                delta
            } else {
                f64::INFINITY
            }
        };
        join_price_error = join_price_error.max(error(curve.call(x), call));
        join_slope_error = join_slope_error.max(error(curve.slope(x), slope));
        join_density_error = join_density_error.max(error(curve.density(x), density));
        min_slope = min_slope.min(slope);
        max_slope = max_slope.max(slope);
        min_density = min_density.min(density);
    }

    for (knots, &[a, b, c, d]) in grid.windows(2).zip(&curve.pieces) {
        let h = knots[1] - knots[0];
        let f0 = 2.0 * c / (h * h);
        let f1 = (2.0 * c + 6.0 * d) / (h * h);
        all_finite &= f0.is_finite() && f1.is_finite();
        // Slopes within tolerance can still let time value dip below
        // zero between knots. Check extrema of call and parity put.
        for u in [0.0, 1.0].into_iter().chain(
            [b, b + h]
                .into_iter()
                .flat_map(|s| stationary(3.0 * d, 2.0 * c, s))
                .filter(|&u| u > 0.0 && u < 1.0),
        ) {
            let call = ((d * u + c) * u + b) * u + a;
            let put = call - (1.0 - (knots[0] + h * u));
            all_finite &= call.is_finite() && put.is_finite();
            min_premium = min_premium.min(call).min(put);
        }
        min_density = min_density.min(f0).min(f1);
        // A quadratic slope can turn only at a zero of the linear density.
        let turn = if d == 0.0 {
            None
        } else {
            let u = -c / (3.0 * d);
            (u > 0.0 && u < 1.0).then_some(u)
        };
        for u in [0.0, 1.0].into_iter().chain(turn) {
            let slope = (b + (2.0 * c + 3.0 * d * u) * u) / h;
            all_finite &= slope.is_finite();
            min_slope = min_slope.min(slope);
            max_slope = max_slope.max(slope);
        }
        let area = h * (f0 + f1) / 2.0;
        mass += area;
        mean += knots[0] * area + h * h * (f0 + 2.0 * f1) / 6.0;
    }
    CurveMeasurement {
        all_finite,
        unbounded_negative_left_tail,
        join_price_error,
        join_slope_error,
        join_density_error,
        min_premium,
        min_slope,
        max_slope,
        min_density,
        mass,
        mean,
    }
}

fn audit_curves(surface: &Surface, tolerance: f64) -> (ShapeAudit, DistributionAudit) {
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
        let measured = measure_curve(curve);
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
fn audit_calendar(surface: &Surface, tolerance: f64) -> CalendarAudit {
    let calendar = &surface.carry().calendar;
    let pairs = calendar.pairs();
    let mut max_violation = 0.0_f64;
    for pair in pairs {
        for (_, gap) in violations(
            surface.curve(pair.earlier()),
            surface.curve(pair.later()),
            0.0,
        ) {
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

/// Compare American prices at fixed listed strikes, in contract units.
pub(crate) fn audit_american_calendar(
    surface: &Surface,
    chain: Option<&PreparedChain<'_>>,
    tolerance: f64,
    mut cache: Option<&mut TerminalPrices>,
) -> Result<AmericanCalendarAudit> {
    let pairs = surface.carry().calendar.pairs();
    let mut report = AmericanCalendarAudit {
        passed: None,
        tolerance,
        max_violation: None,
        checked_pairs: 0,
        total_pairs: pairs.len(),
        comparisons: 0,
        worst: None,
    };
    let Some(chain) = chain else {
        return Ok(report);
    };

    // Positive finite strikes have the same ordering as their unsigned bit patterns.
    let mut listed = vec![BTreeSet::new(); surface.n_expiries()];
    let mut inputs = vec![Vec::new(); surface.n_expiries()];
    for expiry in &chain.expiries {
        if let Some((j, _)) = surface.matching_expiry(expiry) {
            inputs[j].push(expiry.input_index);
            listed[j].extend(
                chain.rows[expiry.rows.clone()]
                    .iter()
                    .map(|q| q.strike.to_bits()),
            );
        }
    }
    for &pair in pairs {
        let (lo, hi) = (pair.earlier(), pair.later());
        let common: Vec<_> = listed[lo]
            .intersection(&listed[hi])
            .map(|&bits| f64::from_bits(bits))
            .collect();
        if !common.is_empty() {
            report.check_pair(
                pair,
                surface.try_expiry(lo)?,
                surface.try_expiry(hi)?,
                [&inputs[lo], &inputs[hi]],
                &common,
                cache.as_deref_mut(),
            )?;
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
        pair: DeliveryPair,
        earlier: Expiry<'_>,
        later: Expiry<'_>,
        inputs: [&[usize]; 2],
        strikes: &[f64],
        mut cache: Option<&mut TerminalPrices>,
    ) -> Result<()> {
        let near = CalendarPricers::new(earlier).at_expiries(inputs[0].iter().copied())?;
        let far = CalendarPricers::new(later).at_expiries(inputs[1].iter().copied())?;
        self.checked_pairs += 1;
        let maximum = self.max_violation.get_or_insert(0.0);
        for kind in [OptionKind::Call, OptionKind::Put] {
            for &strike in strikes {
                self.comparisons += 1;
                let Some((price_lo, price_hi)) = near
                    .compare(
                        &far,
                        kind,
                        strike,
                        self.tolerance,
                        *maximum,
                        cache.as_deref_mut(),
                    )
                    .at_expiries(inputs.into_iter().flatten().copied())?
                else {
                    continue;
                };
                let inversion = price_lo.value() - price_hi.value();
                if inversion > *maximum {
                    *maximum = inversion;
                    self.worst = Some(AmericanCalendarWorst {
                        expiry_lo_index: pair.earlier(),
                        expiry_hi_index: pair.later(),
                        expiry_lo: earlier.label().map(str::to_owned),
                        expiry_hi: later.label().map(str::to_owned),
                        strike,
                        kind,
                        price_lo: price_lo.value(),
                        price_hi: price_hi.value(),
                        inversion,
                    });
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
